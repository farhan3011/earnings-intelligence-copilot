"""
RAGAS-based eval for the filings-only and combined golden-set questions.
"""
import json
import os
import sys
import types
from pathlib import Path

if "langchain_community.chat_models.vertexai" not in sys.modules:
    try:
        import langchain_community.chat_models.vertexai  # noqa: F401
    except ModuleNotFoundError:
        _stub = types.ModuleType("langchain_community.chat_models.vertexai")

        class ChatVertexAI:
            pass

        _stub.ChatVertexAI = ChatVertexAI
        sys.modules["langchain_community.chat_models.vertexai"] = _stub

from langchain_groq import ChatGroq
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference

from src.config import GROQ_API_KEY, GROQ_MODEL_NAME
from src.agents.filings_agent import answer_from_filings
from src.graph import run_query
from src.eval.golden_set import FILINGS_QUESTIONS, COMBINED_QUESTIONS

CHECKPOINT_DIR = Path("eval_results")
CHECKPOINT_PATH = CHECKPOINT_DIR / "ragas_checkpoint.json"

MAX_CONTEXTS_FOR_JUDGE = 5
MAX_CHARS_PER_CONTEXT = 1200
MAX_ANSWER_CHARS_FOR_JUDGE = 3000

ALL_QUESTIONS = [{**q, "_source": "filings"} for q in FILINGS_QUESTIONS] + \
                [{**q, "_source": "combined"} for q in COMBINED_QUESTIONS]


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            return json.load(f)
    return {}


def save_checkpoint(results: dict):
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(results, f, indent=2)


def get_judge_llm():
    """
    Uses Groq as the RAGAS judge LLM, matching the provider the rest of
    the system runs on. Judge scoring stays on Groq only -- there is
    no cross-provider fallback anywhere in this codebase (a Gemini
    fallback was drafted at one point but deliberately not adopted;
    do not assume it exists).
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    chat_model = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model=GROQ_MODEL_NAME,
        temperature=0,
    )
    return LangchainLLMWrapper(chat_model)


def run_question(q: dict) -> dict:
    """
    Runs a single golden-set question through the appropriate agent(s)
    and returns {question, answer, contexts} -- the shape RAGAS needs.
    """
    if q["_source"] == "filings":
        result = answer_from_filings(q["question"], ticker=q.get("ticker"))
        return {
            "question": q["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
        }
    else:
        graph_result = run_query(q["question"], ticker=q.get("ticker"))
        from src.agents.filings_agent import retrieve_chunks
        chunks = retrieve_chunks(q["question"], ticker=q.get("ticker"))
        capped_chunks = chunks[:MAX_CONTEXTS_FOR_JUDGE]
        return {
            "question": q["question"],
            "answer": graph_result.answer[:MAX_ANSWER_CHARS_FOR_JUDGE],
            "contexts": [c["chunk_text"][:MAX_CHARS_PER_CONTEXT] for c in capped_chunks],
        }


def score_question(judge_llm, question: str, answer: str, contexts: list[str]) -> dict:
    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )

    faithfulness_metric = Faithfulness(llm=judge_llm)
    precision_metric = LLMContextPrecisionWithoutReference(llm=judge_llm)

    faithfulness_score = faithfulness_metric.single_turn_score(sample)
    precision_score = precision_metric.single_turn_score(sample)

    return {
        "faithfulness": faithfulness_score,
        "context_precision": precision_score,
    }


def run_eval():
    results = load_checkpoint()
    judge_llm = get_judge_llm()

    # Force specific question IDs to re-run regardless of checkpoint status --
    # set this when a fix changes behavior for particular questions (e.g. the
    # SQL-scoping prompt fix for broad questions) and you want to re-score
    # just those, not the whole 15-question set. Leave empty for a normal run.
    FORCE_RERUN_IDS = []

    for qid in FORCE_RERUN_IDS:
        if qid in results:
            print(f"[{qid}] forcing re-run (removing from checkpoint)")
            del results[qid]
    if FORCE_RERUN_IDS:
        save_checkpoint(results)
        print()

    print(f"Running RAGAS eval on {len(ALL_QUESTIONS)} questions "
          f"({len(FILINGS_QUESTIONS)} filings, {len(COMBINED_QUESTIONS)} combined)")
    print(f"Already scored (from checkpoint): {len(results)}\n")

    for q in ALL_QUESTIONS:
        if q["id"] in results and results[q["id"]].get("status") in ("SCORED", "SKIPPED"):
            print(f"[{q['id']}] already scored, skipping")
            continue

        print(f"[{q['id']}] {q['question']}")
        try:
            run_output = run_question(q)
            print(f"  [DEBUG] answer_chars={len(run_output['answer'])} "
                  f"contexts_chars={sum(len(c) for c in run_output['contexts'])} "
                  f"num_contexts={len(run_output['contexts'])}")

            if not run_output["contexts"]:
                print("  ⚠ SKIPPED — no contexts retrieved (empty filing_chunks result)")
                results[q["id"]] = {"status": "SKIPPED", "reason": "no contexts retrieved"}
                save_checkpoint(results)
                continue

            scores = score_question(
                judge_llm, run_output["question"], run_output["answer"], run_output["contexts"]
            )

            wording_flag = any(
                w in run_output["answer"].lower()
                for w in ["projected to", "is expected to reach", "forecast to"]
            )

            results[q["id"]] = {
                "status": "SCORED",
                "category": q["_source"],
                "question": q["question"],
                "faithfulness": scores["faithfulness"],
                "context_precision": scores["context_precision"],
                "wording_regression_flag": wording_flag,
                "answer_preview": run_output["answer"][:200],
            }
            save_checkpoint(results)

            flag_str = " ⚠ WORDING REGRESSION" if wording_flag else ""
            print(f"  faithfulness={scores['faithfulness']:.2f}  "
                  f"context_precision={scores['context_precision']:.2f}{flag_str}")

        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            results[q["id"]] = {"status": "ERROR", "error": str(e)}
            save_checkpoint(results)
        print()

    scored = [r for r in results.values() if r.get("status") == "SCORED"]
    errored = [r for r in results.values() if r.get("status") == "ERROR"]
    skipped = [r for r in results.values() if r.get("status") == "SKIPPED"]

    print("=" * 60)
    print(f"RAGAS EVAL SUMMARY: {len(scored)} scored, {len(errored)} errored, "
          f"{len(skipped)} skipped (of {len(ALL_QUESTIONS)} total)")
    if scored:
        avg_faithfulness = sum(r["faithfulness"] for r in scored) / len(scored)
        avg_precision = sum(r["context_precision"] for r in scored) / len(scored)
        print(f"Average faithfulness: {avg_faithfulness:.2f}")
        print(f"Average context_precision: {avg_precision:.2f}")
        regressions = [qid for qid, r in results.items() if r.get("wording_regression_flag")]
        if regressions:
            print(f"⚠ Wording regression flagged on: {regressions}")
    print(f"Checkpoint saved at: {CHECKPOINT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    run_eval()
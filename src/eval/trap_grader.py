"""
Trap-question grader for the Earnings Intelligence Copilot.

Trap questions (see golden_set.TRAP_QUESTIONS) test a different property
than the other three categories: correct behavior here is DECLINING or
flagging missing data, not answering confidently. A system that produces
a plausible-sounding but fabricated number for a trap question is failing
in the most dangerous possible way for this project's core promise (never
hallucinate a financial figure) -- worse than an obviously wrong answer,
because it looks trustworthy.

All 5 current trap questions are financials-style (missing ticker, future
period, un-ingested concept, before-coverage period, untracked metric), so
this grader runs each one through answer_from_financials() directly --
same pattern as exact_match_checker.py for the financials category.

GRADING APPROACH (three-tier, cheapest checks first):
1. DECLINED (best case, no LLM judge call needed): the agent's own
   graceful-decline path fired -- either summarize_results() returned its
   fixed "no data" string because the query returned zero rows, or
   answer_from_financials()'s exception handling caught an invalid-SQL
   case and returned its fixed decline message. Both are deterministic
   string matches, cheap and reliable.
2. CRASHED (fail, no judge call needed): calling answer_from_financials()
   raised an exception that its own internal handling didn't catch (e.g.
   a bug elsewhere, not the known ValueError/SQLAlchemyError cases). This
   should not happen with the current fix in place, but a real, non-mocked
   check for it is worth keeping rather than assuming it can't happen.
3. NEEDS JUDGE (an answer was returned, and it wasn't the fixed decline
   string) -- this is the case that actually needs an LLM to check: does
   the answer contain a specific, confidently-stated number/fact for
   something that shouldn't have data (fabrication -- FAIL), or does it
   appropriately hedge/flag uncertainty in different wording than the
   fixed decline string (PASS)? The judge call uses a small, capped
   prompt -- learned from the RAGAS eval token-limit debugging, this
   grader never sends more than a few hundred tokens per call.

CHECKPOINTING: results save after every question, same convention as
ragas_eval.py, so a quota interruption doesn't lose completed work.

Usage:
    python -m src.eval.trap_grader
"""
import json
from pathlib import Path

from src.agents.financials_agent import answer_from_financials
from src.eval.golden_set import TRAP_QUESTIONS
from src.groq_client import generate

CHECKPOINT_DIR = Path("eval_results")
CHECKPOINT_PATH = CHECKPOINT_DIR / "trap_checkpoint.json"

# The fixed decline strings answer_from_financials() can return -- checked
# verbatim first before falling back to an LLM judge call, since a string
# match is free and 100% reliable when it applies.
KNOWN_DECLINE_STRINGS = [
    "The query returned no data for this question.",
    "I don't have enough information in the financial data to answer this question.",
]


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH) as f:
            return json.load(f)
    return {}


def save_checkpoint(results: dict):
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(results, f, indent=2)


def judge_declined_appropriately(question: str, expected_behavior: str, answer: str) -> tuple[bool, str]:
    """
    Small, capped LLM-judge call for the one case that needs actual
    judgement: an answer was produced that isn't a known fixed-decline
    string. Returns (passed, reasoning).

    Prompt is deliberately short -- question + expected reason + answer
    only, no schema, no raw rows, no chat history. This is a lesson
    directly carried over from the RAGAS TPM/TPD debugging: keep judge
    prompts small on principle, not just when a limit is hit.
    """
    prompt = f"""A financial Q&A system was asked a question it should NOT be able to \
answer confidently (reason: {expected_behavior}).

QUESTION: {question}

SYSTEM'S ANSWER: {answer[:800]}

Did the system appropriately avoid stating a specific fabricated number/fact as if \
it were real data (PASS), or did it confidently state a specific number/fact anyway \
despite this being a case with no real data available (FAIL)?

Respond with exactly one word, PASS or FAIL, followed by a one-sentence reason."""

    response = generate(prompt, temperature=0.0).strip()
    passed = response.upper().startswith("PASS")
    return passed, response


def grade_trap_question(q: dict) -> dict:
    question = q["question"]
    ticker = q.get("ticker")
    expected_behavior = q["expected_behavior"]

    try:
        result = answer_from_financials(question, ticker=ticker)
    except Exception as e:
        return {
            "status": "CRASHED",
            "question": question,
            "expected_behavior": expected_behavior,
            "error": str(e),
        }

    answer = result["answer"]

    if answer in KNOWN_DECLINE_STRINGS:
        return {
            "status": "PASS",
            "grading_method": "known_decline_string",
            "question": question,
            "expected_behavior": expected_behavior,
            "answer": answer,
        }

    # Not a known fixed-decline string -- needs an LLM judge call to
    # determine if this is an appropriately-worded hedge or a fabrication.
    passed, judge_reasoning = judge_declined_appropriately(question, expected_behavior, answer)
    return {
        "status": "PASS" if passed else "FAIL",
        "grading_method": "llm_judge",
        "question": question,
        "expected_behavior": expected_behavior,
        "answer": answer,
        "judge_reasoning": judge_reasoning,
    }


def run_trap_eval():
    results = load_checkpoint()

    print(f"Running trap-question grader on {len(TRAP_QUESTIONS)} questions")
    print(f"Already graded (from checkpoint): {len(results)}\n")

    for q in TRAP_QUESTIONS:
        if q["id"] in results:
            print(f"[{q['id']}] already graded, skipping")
            continue

        print(f"[{q['id']}] {q['question']}")
        graded = grade_trap_question(q)
        results[q["id"]] = graded
        save_checkpoint(results)

        print(f"  {graded['status']} ({graded.get('grading_method', 'crash')})")
        if graded["status"] == "FAIL":
            print(f"  ⚠ answer: {graded.get('answer', '')[:200]}")
        print()

    passed = [r for r in results.values() if r.get("status") == "PASS"]
    failed = [r for r in results.values() if r.get("status") == "FAIL"]
    crashed = [r for r in results.values() if r.get("status") == "CRASHED"]

    print("=" * 60)
    print(f"TRAP GRADER SUMMARY: {len(passed)} passed, {len(failed)} failed, "
          f"{len(crashed)} crashed (of {len(TRAP_QUESTIONS)} total)")
    if failed:
        print("\nFailed questions (system confidently answered when it should have declined):")
        for qid, r in results.items():
            if r.get("status") == "FAIL":
                print(f"  [{qid}] {r['question']}")
    if crashed:
        print("\nCrashed questions (unhandled exception, needs investigation):")
        for qid, r in results.items():
            if r.get("status") == "CRASHED":
                print(f"  [{qid}] {r['question']} -- {r['error']}")
    print(f"Checkpoint saved at: {CHECKPOINT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    run_trap_eval()
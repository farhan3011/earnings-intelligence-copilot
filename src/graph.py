r"""
LangGraph orchestration for the Earnings Intelligence Copilot MVP.

Graph shape:

    START --> filings_node -----> synthesis_node   --\
          \                                          finalize_node --> END
           \-> financials_node -> crosscheck_node --/          /
                      |________________________________________|

filings_node and financials_node fan out from START independently.
Both synthesis_node and crosscheck_node depend only on filings+financials
(not on each other), so LangGraph runs them in the SAME superstep --
adding the Cross-Check Agent does not add wall-clock latency to the
critical path, only one additional (small, capped) LLM call happening
concurrently with synthesis.

finalize_node fans in from both synthesis and crosscheck, attaching the
Cross-Check Agent's structured contradiction finding onto the final
SynthesizedAnswer object -- as real schema fields (see schemas.py), not
text the synthesis LLM might or might not remember to mention.

For the MVP we use fixed routing (every question always hits both
agents) rather than a separate Router/Planner agent that decides which
agents to call -- that's documented as Phase 2 in the architecture doc.

Usage:
    from src.graph import run_query
    result = run_query("What was Apple's revenue trend and what risks did they cite?", ticker="AAPL")
"""
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, START, END

from src.agents.filings_agent import answer_from_filings
from src.agents.financials_agent import answer_from_financials
from src.agents.synthesis_agent import synthesize
from src.agents.crosscheck_agent import cross_check
from src.schemas import SynthesizedAnswer


class GraphState(TypedDict):
    question: str
    ticker: Optional[str]
    filings_result: Optional[dict]
    financials_result: Optional[dict]
    synthesized_answer: Optional[SynthesizedAnswer]
    crosscheck_result: Optional[dict]
    final_answer: Optional[SynthesizedAnswer]


def filings_node(state: GraphState) -> dict:
    result = answer_from_filings(state["question"], ticker=state.get("ticker"))
    return {"filings_result": result}


def financials_node(state: GraphState) -> dict:
    result = answer_from_financials(state["question"], ticker=state.get("ticker"))
    return {"financials_result": result}


def synthesis_node(state: GraphState) -> dict:
    synthesized = synthesize(
        question=state["question"],
        filings_result=state["filings_result"],
        financials_result=state["financials_result"],
    )
    return {"synthesized_answer": synthesized}


def crosscheck_node(state: GraphState) -> dict:
    result = cross_check(
        question=state["question"],
        filings_result=state["filings_result"],
        financials_result=state["financials_result"],
    )
    return {"crosscheck_result": result}


def finalize_node(state: GraphState) -> dict:
    """
    Waits for both synthesis and cross-check to complete, then attaches
    the cross-check's structured finding onto the synthesized answer.

    Uses a copy-with-update rather than direct attribute assignment, so
    this doesn't depend on whether SynthesizedAnswer happens to be
    mutable. Tries Pydantic v2's model_copy first, falls back to v1's
    copy() -- same defensive-of-version pattern used for citation
    serialization in app.py, since this project doesn't pin an exact
    Pydantic version anywhere.
    """
    synthesized = state["synthesized_answer"]
    crosscheck = state["crosscheck_result"] or {"contradiction_detected": False, "note": None}

    update_fields = {
        "contradiction_detected": crosscheck["contradiction_detected"],
        "contradiction_note": crosscheck["note"],
    }

    if hasattr(synthesized, "model_copy"):
        final = synthesized.model_copy(update=update_fields)
    else:
        final = synthesized.copy(update=update_fields)

    return {"final_answer": final}


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("filings", filings_node)
    graph.add_node("financials", financials_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("crosscheck", crosscheck_node)
    graph.add_node("finalize", finalize_node)

    # Fan-out: both sub-agents start from START independently
    graph.add_edge(START, "filings")
    graph.add_edge(START, "financials")

    # Fan-in: synthesis and crosscheck both wait for both sub-agents,
    # and run in parallel with EACH OTHER (neither depends on the other)
    graph.add_edge("filings", "synthesis")
    graph.add_edge("financials", "synthesis")
    graph.add_edge("filings", "crosscheck")
    graph.add_edge("financials", "crosscheck")

    # Final fan-in: finalize waits for both synthesis and crosscheck
    graph.add_edge("synthesis", "finalize")
    graph.add_edge("crosscheck", "finalize")

    graph.add_edge("finalize", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_query(question: str, ticker: str | None = None) -> SynthesizedAnswer:
    app = get_graph()
    initial_state: GraphState = {
        "question": question,
        "ticker": ticker,
        "filings_result": None,
        "financials_result": None,
        "synthesized_answer": None,
        "crosscheck_result": None,
        "final_answer": None,
    }
    final_state = app.invoke(initial_state)
    return final_state["final_answer"]


if __name__ == "__main__":
    # Full end-to-end test -- run with: python -m src.graph
    result = run_query(
        "What was Apple's recent revenue trend, and what risks does the company cite in its filings?",
        ticker="AAPL",
    )
    print("QUESTION:", result.question)
    print("\nANSWER:\n", result.answer)
    print(f"\n{len(result.filing_citations)} filing citation(s), {len(result.financial_citations)} financial citation(s)")
    if result.contradiction_detected:
        print(f"\n⚠ CONTRADICTION FLAGGED: {result.contradiction_note}")
    else:
        print("\nNo contradiction detected between sub-agent answers.")
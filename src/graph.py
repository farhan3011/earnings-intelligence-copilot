r"""
LangGraph orchestration for the Earnings Intelligence Copilot MVP.

Graph shape:

    START --> filings_node -----> synthesis_node --> END
          \-> financials_node --/

filings_node and financials_node run independently (neither depends on
the other's output), so LangGraph runs them as a fan-out from START.
synthesis_node only runs once BOTH have completed (fan-in) -- this is
LangGraph's "superstep" model: a node waits for all its incoming edges
before executing.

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
from src.schemas import SynthesizedAnswer


class GraphState(TypedDict):
    question: str
    ticker: Optional[str]
    filings_result: Optional[dict]
    financials_result: Optional[dict]
    final_answer: Optional[SynthesizedAnswer]


def filings_node(state: GraphState) -> dict:
    result = answer_from_filings(state["question"], ticker=state.get("ticker"))
    return {"filings_result": result}


def financials_node(state: GraphState) -> dict:
    result = answer_from_financials(state["question"], ticker=state.get("ticker"))
    return {"financials_result": result}


def synthesis_node(state: GraphState) -> dict:
    final = synthesize(
        question=state["question"],
        filings_result=state["filings_result"],
        financials_result=state["financials_result"],
    )
    return {"final_answer": final}


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("filings", filings_node)
    graph.add_node("financials", financials_node)
    graph.add_node("synthesis", synthesis_node)

    # Fan-out: both agents start from START independently
    graph.add_edge(START, "filings")
    graph.add_edge(START, "financials")

    # Fan-in: synthesis waits for both to finish
    graph.add_edge("filings", "synthesis")
    graph.add_edge("financials", "synthesis")

    graph.add_edge("synthesis", END)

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
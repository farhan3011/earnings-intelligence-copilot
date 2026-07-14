"""
Cross-Check Agent -- compares the Filings Agent's and Financials Agent's
answers for GENUINE factual contradiction (not just difference in topic
or focus, which is normal and expected -- filings discuss risks/context,
financials report numbers).

This makes structured, testable what synthesis_agent.py's prompt could
previously only hope the LLM remembered to do ("If the two sources
conflict, note the discrepancy explicitly"). That instruction lives
inside a prompt that's also busy merging two answers into prose; this
agent's only job is the contradiction check itself, run independently
and in parallel with synthesis (see graph.py), then attached to the
final answer as a real schema field rather than text the LLM might or
might not mention.

Deliberately narrow scope: this checks whether the two ALREADY-GENERATED
natural-language sub-answers assert incompatible facts about the same
specific claim -- it does not re-derive numbers or re-check SQL
correctness (that's what the AND/OR structural validator and the row-cap
logic already do at the Financials Agent level).

Usage:
    from src.agents.crosscheck_agent import cross_check
    result = cross_check(question, filings_result, financials_result)
    # result = {"contradiction_detected": bool, "note": str | None}
"""
import re

from src.groq_client import generate

MAX_ANSWER_CHARS_FOR_CROSSCHECK = 1200


def cross_check(question: str, filings_result: dict, financials_result: dict) -> dict:
    filings_answer = (filings_result.get("answer") or "")[:MAX_ANSWER_CHARS_FOR_CROSSCHECK]
    financials_answer = (financials_result.get("answer") or "")[:MAX_ANSWER_CHARS_FOR_CROSSCHECK]

    if not filings_answer.strip() or not financials_answer.strip():
        return {"contradiction_detected": False, "note": None}

    prompt = f"""Two sub-systems answered parts of the same question. Check ONLY for a
GENUINE factual contradiction -- both answers stating incompatible facts about the
SAME specific number, metric, or event. Do NOT flag normal differences in topic or
focus (e.g. one discusses risks while the other reports a number -- that is expected,
not a contradiction). Only flag it if a reasonable reader would see the two answers
as literally disagreeing about the same fact.

QUESTION: {question}

ANSWER A (from structured financial data):
{financials_answer}

ANSWER B (from filing text):
{filings_answer}

Respond in EXACTLY this format, nothing else:
CONTRADICTION: YES or NO
NOTE: <one sentence describing the contradiction, or "none" if NO>"""

    response = generate(prompt, temperature=0.0).strip()

    contradiction_match = re.search(r"CONTRADICTION:\s*(YES|NO)", response, re.IGNORECASE)
    note_match = re.search(r"NOTE:\s*(.+)", response, re.IGNORECASE | re.DOTALL)

    contradiction_detected = bool(
        contradiction_match and contradiction_match.group(1).upper() == "YES"
    )
    note = None
    if contradiction_detected and note_match:
        note_text = note_match.group(1).strip()
        if note_text.lower() not in ("none", "n/a", ""):
            note = note_text

    return {"contradiction_detected": contradiction_detected, "note": note}


if __name__ == "__main__":
    fake_filings = {"answer": "Apple stated its revenue grew 12% year-over-year, driven by strong iPhone demand."}
    fake_financials = {"answer": "Apple's revenue decreased from $143.8 billion to $111.2 billion quarter-over-quarter."}
    result = cross_check("What was Apple's revenue trend?", fake_filings, fake_financials)
    print(result)
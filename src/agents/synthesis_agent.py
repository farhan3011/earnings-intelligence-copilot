"""
Synthesis Agent -- takes the outputs of the Filings Agent (RAG over
filing text) and the Financials Agent (text-to-SQL over structured data)
and merges them into one coherent final answer.

Important design choice: we do NOT ask the LLM to invent citations here.
Citations already exist as real, structured data from each upstream
agent (filing URLs, SQL queries + rows) -- the LLM's only job is to
merge the two answer texts into one coherent narrative. This avoids a
whole class of citation-hallucination bugs where an LLM asked to "add
citations" fabricates plausible-looking but wrong ones.
"""
from src.groq_client import generate
from src.schemas import SynthesizedAnswer, FilingCitation, FinancialCitation


def synthesize(question: str, filings_result: dict, financials_result: dict) -> SynthesizedAnswer:
    prompt = f"""You are a financial analyst assistant. You have two partial answers to the
same question, one drawn from company filings (qualitative) and one from structured
financial data (quantitative). Merge them into a single, coherent answer.

Do not introduce any new facts or numbers -- only combine and rephrase what's given.
If the two sources conflict, note the discrepancy explicitly rather than picking one silently.

IMPORTANT -- data provenance rules:
- All financial figures in the "ANSWER FROM FINANCIAL DATA" section below come
  directly from the company's actual filed SEC filings (10-K/10-Q), retrieved
  via validated SQL against structured XBRL data. They are REAL,
  ALREADY-REPORTED historical figures, never forecasts, estimates, or
  projections -- regardless of how recent the fiscal period is.
- Do NOT use forward-looking language ("projected", "expected to reach",
  "forecast", "is anticipated to be") for any number provided to you here.
  Use past-tense, factual language ("was", "reported", "reached") instead.
- The ONLY exception: if the "ANSWER FROM FILINGS" text itself explicitly
  discusses a genuine forward-looking statement or guidance the company made
  -- in that case, and only that case, you may use forward-looking language,
  and should attribute it clearly to the company's own statement (e.g. "the
  company stated it expects...").

QUESTION: {question}

ANSWER FROM FILINGS (qualitative, from 10-K/10-Q text):
{filings_result.get('answer', 'No filing-based answer available.')}

ANSWER FROM FINANCIAL DATA (quantitative, from structured database):
{financials_result.get('answer', 'No financial-data-based answer available.')}

MERGED ANSWER:"""

    merged_answer = generate(prompt, temperature=0.2)

    filing_citations = [
        FilingCitation(
            ticker=s["ticker"],
            form_type=s["form_type"],
            filing_date=s["filing_date"],
            source_url=s["source_url"],
        )
        for s in filings_result.get("sources", [])
    ]

    financial_citations = []
    if financials_result.get("sql_query"):
        financial_citations.append(
            FinancialCitation(
                sql_query=financials_result["sql_query"],
                raw_rows=[
                    {k: str(v) for k, v in row.items()}  # stringify Decimals etc. for clean serialization
                    for row in financials_result.get("raw_rows", [])
                ],
            )
        )

    return SynthesizedAnswer(
        question=question,
        answer=merged_answer,
        filing_citations=filing_citations,
        financial_citations=financial_citations,
    )
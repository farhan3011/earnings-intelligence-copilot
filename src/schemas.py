"""
Pydantic schemas for the Synthesis Agent's output. Forcing the final
answer through a validated schema (rather than trusting free-form LLM
text) means downstream consumers -- a UI, an API response, an eval
script -- can rely on a guaranteed shape instead of parsing prose.
"""
from pydantic import BaseModel


class FilingCitation(BaseModel):
    source_type: str = "filing"
    ticker: str
    form_type: str
    filing_date: str
    source_url: str


class FinancialCitation(BaseModel):
    source_type: str = "financial_data"
    sql_query: str
    raw_rows: list[dict]


class SynthesizedAnswer(BaseModel):
    question: str
    answer: str
    filing_citations: list[FilingCitation]
    financial_citations: list[FinancialCitation]
    contradiction_detected: bool = False
    contradiction_note: str | None = None
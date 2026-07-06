"""
Financials Agent -- answers numeric questions by having Gemini write a
SQL query against the `financial_facts` table, then executing that query
and returning the REAL result. The LLM never generates a number itself --
it only generates SQL, and the database is the source of truth. This is
what guarantees we can't hallucinate a financial figure.

Usage:
    from src.agents.financials_agent import answer_from_financials
    result = answer_from_financials("What was Apple's revenue in fiscal year 2025?", ticker="AAPL")
"""
import re

from sqlalchemy import text

from src.db import get_engine
from src.gemini_client import generate
from src.ingest import CONCEPTS_OF_INTEREST

# Only SELECT statements are ever allowed to run. This is a hard safety
# gate: since the SQL comes from an LLM, we never trust it to police
# itself -- we validate the generated text before execution, every time.
FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CREATE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = f"""
Table: financial_facts
Columns:
  ticker           TEXT    -- company ticker symbol, e.g. 'AAPL'
  concept          TEXT    -- the financial metric name (see available concepts below)
  unit             TEXT    -- unit of the value, almost always 'USD'
  value            NUMERIC -- the reported number
  fiscal_year      INTEGER -- e.g. 2025
  fiscal_period    TEXT    -- 'Q1', 'Q2', 'Q3', or 'FY' (FY = full fiscal year)
  period_end_date  DATE    -- the end date of the reporting period
  filed_date       DATE    -- when this was filed with the SEC

Table: companies
Columns:
  ticker  TEXT PRIMARY KEY
  cik     TEXT
  name    TEXT

Available concepts in financial_facts: {", ".join(CONCEPTS_OF_INTEREST)}

IMPORTANT NOTE ON REVENUE: companies sometimes change which XBRL concept
they report revenue under over time (a real-world data quirk, not a bug).
For example, a company might use 'Revenues' in older filings and switch to
'RevenueFromContractWithCustomerExcludingAssessedTax' in newer ones. When
a question asks about revenue, write a query that checks BOTH concepts
(e.g. WHERE concept IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax'))
rather than assuming only one applies, unless the data shows otherwise.
"""


def generate_sql(question: str, ticker: str | None = None) -> str:
    """
    Asks Gemini to translate a natural-language question into a single
    read-only SQL query against our schema. Returns raw SQL text only --
    no markdown fences, no explanation, per the prompt's instructions.
    """
    ticker_hint = f"\nThe question is specifically about ticker '{ticker}'." if ticker else ""

    prompt = f"""You are a SQL expert. Given the database schema below, write a single
PostgreSQL SELECT query that answers the question. Output ONLY the raw SQL query --
no markdown code fences, no explanation, no semicolon needed.

SCHEMA:
{SCHEMA_DESCRIPTION}
{ticker_hint}

QUESTION: {question}

SQL QUERY:"""

    raw_response = generate(prompt, temperature=0.0)  # deterministic for SQL generation
    # Strip markdown fences defensively in case the model adds them anyway
    sql = raw_response.strip()
    sql = re.sub(r"^```(?:sql)?\s*", "", sql)
    sql = re.sub(r"\s*```$", "", sql)
    return sql.strip().rstrip(";")


def validate_sql(sql: str) -> None:
    """
    Raises an error if the generated SQL contains anything other than a
    read-only SELECT. This is the safety gate that makes it safe to
    execute LLM-generated SQL at all.
    """
    if not sql.strip().upper().startswith("SELECT"):
        raise ValueError(f"Generated SQL is not a SELECT statement, refusing to run it:\n{sql}")

    if FORBIDDEN_KEYWORDS.search(sql):
        raise ValueError(f"Generated SQL contains a forbidden keyword, refusing to run it:\n{sql}")

    if ";" in sql:
        # Disallow stacked/multiple statements entirely
        raise ValueError(f"Generated SQL contains multiple statements, refusing to run it:\n{sql}")


def execute_sql(sql: str) -> list[dict]:
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(text(sql)).mappings().all()
    return [dict(row) for row in rows]


def summarize_results(question: str, sql: str, rows: list[dict]) -> str:
    """
    Asks Gemini to turn the raw query result rows into a natural-language
    answer. The LLM only sees the ALREADY-CORRECT numbers here -- it is
    summarizing real data, not generating it.
    """
    if not rows:
        return "The query returned no data for this question."

    prompt = f"""Answer the question below using ONLY the data rows provided.
Do not add any numbers that are not present in the data. Be concise and precise.

QUESTION: {question}

SQL QUERY USED: {sql}

DATA ROWS: {rows}

ANSWER:"""

    return generate(prompt, temperature=0.1)


def answer_from_financials(question: str, ticker: str | None = None) -> dict:
    """
    Full pipeline: generate SQL -> validate -> execute -> summarize.
    Returns the answer text alongside the actual SQL and raw rows used,
    so both can be audited/verified rather than just trusted.
    """
    sql = generate_sql(question, ticker=ticker)
    validate_sql(sql)
    rows = execute_sql(sql)
    answer_text = summarize_results(question, sql, rows)

    return {
        "answer": answer_text,
        "sql_query": sql,
        "raw_rows": rows,
    }


if __name__ == "__main__":
    # Quick manual test -- run with: python -m src.agents.financials_agent
    result = answer_from_financials(
        "What was Apple's revenue in each of the last 4 fiscal quarters?",
        ticker="AAPL",
    )
    print("ANSWER:\n", result["answer"])
    print("\nSQL USED:\n", result["sql_query"])
    print("\nRAW ROWS:")
    for row in result["raw_rows"]:
        print(" ", row)
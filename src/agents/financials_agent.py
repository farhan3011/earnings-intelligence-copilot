"""
Financials Agent -- answers numeric questions by having an LLM write a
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
from src.groq_client import generate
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

CRITICAL SQL CORRECTNESS RULES:
1. When a column can match multiple values (e.g. several fiscal_period
   values, several concept values), ALWAYS use `column IN (...)`.
   NEVER chain multiple `column = value1 OR column = value2` conditions.
2. If you ever do combine AND and OR in the same WHERE clause, you MUST
   wrap the OR condition in parentheses. Remember: in SQL, AND binds
   tighter than OR, so `WHERE ticker = 'X' AND a = 1 OR a = 2` actually
   means `WHERE (ticker = 'X' AND a = 1) OR a = 2` -- this silently
   removes the ticker filter from some branches and will return rows for
   EVERY ticker, not just the one asked about. This is a serious
   correctness bug -- avoid it by using IN() instead of chained OR
   whenever possible.

Example of the CORRECT pattern for "Apple's revenue in each of the last
4 fiscal quarters":
  SELECT fiscal_year, fiscal_period, value
  FROM financial_facts
  WHERE ticker = 'AAPL'
    AND concept IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax')
    AND fiscal_period IN ('Q1', 'Q2', 'Q3', 'Q4')
  ORDER BY period_end_date DESC
  LIMIT 4
"""


def generate_sql(question: str, ticker: str | None = None) -> str:
    """
    Asks the LLM to translate a natural-language question into a single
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

    # Extra defensive check: a bare (unparenthesized) OR appearing after a
    # WHERE clause that also has a ticker filter is a strong signal of the
    # AND/OR precedence bug the prompt warns against -- where `ticker = 'X'
    # AND a = 1 OR a = 2` silently scopes only the first branch to that
    # ticker. Found via eval: Llama 3.3 generated exactly this pattern on
    # the very first real test after switching providers, returning data
    # for every ticker instead of just the one asked about. This regex
    # flags (not fully proves) the pattern so a bad query fails loud
    # instead of silently returning wrong-but-plausible-looking data.
    where_clause_match = re.search(r"\bWHERE\b(.*?)(?:\bGROUP BY\b|\bORDER BY\b|\bLIMIT\b|$)", sql, re.IGNORECASE | re.DOTALL)
    if where_clause_match:
        where_clause = where_clause_match.group(1)
        has_ticker_filter = re.search(r"\bticker\s*=", where_clause, re.IGNORECASE)
        # bare OR = an OR that isn't inside any parentheses
        depth = 0
        bare_or_found = False
        i = 0
        while i < len(where_clause):
            ch = where_clause[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and where_clause[i:i+2].upper() == "OR" and \
                 (i == 0 or not where_clause[i-1].isalnum()) and \
                 (i + 2 >= len(where_clause) or not where_clause[i+2].isalnum()):
                bare_or_found = True
                break
            i += 1
        if has_ticker_filter and bare_or_found:
            raise ValueError(
                "Generated SQL has a ticker filter combined with an unparenthesized OR -- "
                "this is likely the AND/OR precedence bug where the ticker filter only "
                f"applies to part of the WHERE clause. Refusing to run it:\n{sql}"
            )


def execute_sql(sql: str) -> list[dict]:
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(text(sql)).mappings().all()
    return [dict(row) for row in rows]


def summarize_results(question: str, sql: str, rows: list[dict]) -> str:
    """
    Asks the LLM to turn the raw query result rows into a natural-language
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
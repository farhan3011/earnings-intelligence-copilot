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
from sqlalchemy.exc import SQLAlchemyError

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

# Safety cap on how many raw SQL result rows get stringified into the
# summarization prompt. See summarize_results() -- this is a second,
# independent layer of defense; the SCHEMA_DESCRIPTION prompt fix below
# is meant to stop oversized result sets at the SQL-generation stage
# itself, but this cap stays in place regardless, since a prompt-level
# instruction can't be trusted alone (same philosophy as the AND/OR
# precedence fix: prompt guidance + structural/defensive backstop).
MAX_ROWS_IN_SUMMARY_PROMPT = 25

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

IMPORTANT NOTE ON QUESTIONS THIS SCHEMA CANNOT ANSWER: if a question asks
about a ticker, concept, or metric that is not clearly covered by the
columns/concepts above (e.g. a metric not in the concepts list, a company
not plausibly in a `companies` table of large-cap US tickers, or a period
clearly outside typical SEC EDGAR coverage), write a query that will
correctly return zero rows rather than guessing at a similar-sounding
concept or ticker (e.g. do not substitute a different concept name that
merely sounds related). Returning zero real rows for an unanswerable
question is the CORRECT outcome -- do not try to force an answer.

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
3. SCOPE FOR BROAD/OPEN-ENDED QUESTIONS: if the question does not specify
   a particular fiscal year, quarter, or metric (e.g. "give a financial
   overview", "how has the company performed", "summarize their
   financials"), do NOT select every concept across all available history.
   Instead:
     - Default to the most recent 8 quarters of data (ORDER BY
       period_end_date DESC LIMIT 32 as a starting point for a single
       ticker across multiple concepts -- adjust LIMIT proportionally if
       selecting fewer concepts).
     - Prefer the highest-level/most representative concepts for an
       "overview" (Revenues or RevenueFromContractWithCustomerExcludingAssessedTax,
       NetIncomeLoss, Assets) rather than every available concept, unless
       the question specifically asks for a detailed/comprehensive
       breakdown.
   This matters in practice: an ungated broad query against this schema
   can return 400+ rows, which is both unnecessary for a natural-language
   summary and can exceed downstream LLM request-size limits.
4. If the question DOES ask for full historical detail or explicitly asks
   to cover "all" periods/years, ignore rule 3's default windowing and
   query the full range as asked -- rule 3 is a default for vague
   questions, not a hard ceiling on all queries.

Example of the CORRECT pattern for "Apple's revenue in each of the last
4 fiscal quarters":
  SELECT fiscal_year, fiscal_period, value
  FROM financial_facts
  WHERE ticker = 'AAPL'
    AND concept IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax')
    AND fiscal_period IN ('Q1', 'Q2', 'Q3', 'Q4')
  ORDER BY period_end_date DESC
  LIMIT 4

Example of the CORRECT pattern for a BROAD question like "Give a
financial overview of Meta":
  SELECT concept, fiscal_year, fiscal_period, value, period_end_date
  FROM financial_facts
  WHERE ticker = 'META'
    AND concept IN ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'NetIncomeLoss', 'Assets')
  ORDER BY period_end_date DESC
  LIMIT 24
"""


# Matches phrases like "last 4 quarters", "last 3 fiscal years", "past 8
# quarters" -- used to detect an EXPLICIT scope the question asked for, so
# coverage can be checked precisely (actual distinct periods returned vs.
# the number the question itself specified) rather than guessed at.
_EXPLICIT_SCOPE_PATTERN = re.compile(
    r"\b(?:last|past)\s+(\d+)\s+(fiscal\s+)?(quarter|year)s?\b", re.IGNORECASE
)

# Words that signal the question wants to see a trend/change over multiple
# periods, even without an explicit count -- a single data point can't
# show a trend, so this is a separate (weaker) signal from the explicit
# scope pattern above.
_TREND_KEYWORDS = ("trend", "change", "history", "historical", "over time", "compare")


def _detect_expected_scope(question: str) -> int | None:
    """
    Returns the number of distinct periods the question explicitly asked
    for (e.g. "last 4 quarters" -> 4), or None if no explicit count is
    present in the question text.
    """
    match = _EXPLICIT_SCOPE_PATTERN.search(question)
    if match:
        return int(match.group(1))
    return None


def _implies_trend(question: str) -> bool:
    q_lower = question.lower()
    return any(kw in q_lower for kw in _TREND_KEYWORDS)


def assess_coverage(question: str, rows: list[dict]) -> dict:
    """
    Compares what the question implied it needed against what the SQL
    result actually contains, and produces a coverage assessment. This is
    about honesty, not correctness -- the returned numbers are always
    real (guaranteed by the SQL-only-generates-a-query design), but a
    query can be technically correct while still covering less data than
    the question implied ("show me the trend" but only 1 period of data
    actually exists/was returned) -- that's worth surfacing rather than
    silently answering as if the picture were complete.

    Returns:
        {
            "num_rows": int,
            "distinct_periods": int,
            "expected_periods": int | None,   # from explicit "last N ..." phrasing, if present
            "low_coverage": bool,
            "coverage_note": str | None,      # human-readable caveat, or None if coverage is fine
        }
    """
    num_rows = len(rows)
    distinct_periods = len({(r.get("fiscal_year"), r.get("fiscal_period")) for r in rows})
    expected_periods = _detect_expected_scope(question)

    low_coverage = False
    coverage_note = None

    if expected_periods is not None and distinct_periods < expected_periods:
        low_coverage = True
        coverage_note = (
            f"The question asked for {expected_periods} periods, but only "
            f"{distinct_periods} period(s) of data were available."
        )
    elif _implies_trend(question) and distinct_periods <= 1:
        low_coverage = True
        coverage_note = (
            "The question implies a trend or comparison over time, but only "
            f"{distinct_periods} period(s) of data were available -- not enough "
            "to show a meaningful trend."
        )

    return {
        "num_rows": num_rows,
        "distinct_periods": distinct_periods,
        "expected_periods": expected_periods,
        "low_coverage": low_coverage,
        "coverage_note": coverage_note,
    }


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


def summarize_results(question: str, sql: str, rows: list[dict], coverage: dict | None = None) -> str:
    """
    Asks the LLM to turn the raw query result rows into a natural-language
    answer. The LLM only sees the ALREADY-CORRECT numbers here -- it is
    summarizing real data, not generating it.

    Rows are capped at MAX_ROWS_IN_SUMMARY_PROMPT before being included in
    the prompt -- this only affects how many rows the LLM describes, not
    which SQL ran or what data was retrieved (raw_rows returned to the
    caller is always the full, uncapped set).

    If `coverage` indicates low_coverage, its note is appended to the
    answer verbatim (not passed through the LLM) -- this keeps the caveat
    exact and guaranteed-present rather than relying on the LLM to
    remember to mention it.
    """
    if not rows:
        return "The query returned no data for this question."

    rows_for_prompt = rows[:MAX_ROWS_IN_SUMMARY_PROMPT]
    truncated_note = ""
    if len(rows) > MAX_ROWS_IN_SUMMARY_PROMPT:
        truncated_note = (
            f"\n\n(Note: query returned {len(rows)} rows total; showing the first "
            f"{MAX_ROWS_IN_SUMMARY_PROMPT} for this summary.)"
        )

    prompt = f"""Answer the question below using ONLY the data rows provided.
Do not add any numbers that are not present in the data. Be concise and precise.

QUESTION: {question}

SQL QUERY USED: {sql}

DATA ROWS: {rows_for_prompt}{truncated_note}

ANSWER:"""

    answer_text = generate(prompt, temperature=0.1)

    if coverage and coverage.get("low_coverage") and coverage.get("coverage_note"):
        answer_text = f"{answer_text}\n\n⚠ Coverage note: {coverage['coverage_note']}"

    return answer_text


def answer_from_financials(question: str, ticker: str | None = None) -> dict:
    """
    Full pipeline: generate SQL -> validate -> execute -> summarize.
    Returns the answer text alongside the actual SQL and raw rows used,
    so both can be audited/verified rather than just trusted.

    Gracefully handles the case where the question can't be answered at
    all -- either because the LLM couldn't produce valid SQL for it
    (validate_sql raises ValueError) or because the query itself fails
    at the database level (e.g. referencing something structurally
    invalid). In both cases, returns a clear "cannot answer" result
    instead of letting the exception propagate -- this matters because
    an uncaught exception here previously meant a single unanswerable
    sub-question could crash the entire LangGraph run for a combined
    question, rather than the system degrading gracefully and still
    returning whatever the Filings Agent found.
    """
    try:
        sql = generate_sql(question, ticker=ticker)
        validate_sql(sql)
        rows = execute_sql(sql)
    except (ValueError, SQLAlchemyError) as e:
        return {
            "answer": "I don't have enough information in the financial data to answer this question.",
            "sql_query": None,
            "raw_rows": [],
            "declined": True,
            "decline_reason": str(e),
            "coverage": None,
        }

    coverage = assess_coverage(question, rows)
    answer_text = summarize_results(question, sql, rows, coverage=coverage)

    return {
        "answer": answer_text,
        "sql_query": sql,
        "raw_rows": rows,
        "declined": False,
        "coverage": coverage,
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
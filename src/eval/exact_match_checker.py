"""
Exact-match checker for the Financials Agent / financials-only golden set questions.

Design: does NOT hardcode expected numbers. For each golden-set financials
question, it queries `financial_facts` directly (the same table the agent's
generated SQL hits) to get real ground truth at run time. This means the
checker stays correct even after re-ingestion or when the DB is extended
with new tickers/years — nothing to update by hand.

Grading approach:
- Run the question through the full graph (run_query) exactly as a user would.
- Extract every number that appears in the answer text.
- Compare against the ground-truth value(s) pulled from Postgres, with a
  small relative tolerance (handles $111,184,000,000 vs "$111.18 billion"
  style rounding differences, not just exact string match).
- PASS if the ground-truth value appears (within tolerance) anywhere in the
  extracted numbers. FAIL otherwise, with both sets printed for debugging.

Usage:
    python -m src.eval.exact_match_checker
"""

import re
import sys
from decimal import Decimal
from typing import List, Optional

import psycopg2
import psycopg2.extras

from src.config import DATABASE_URL
from src.graph import run_query
from src.eval.golden_set import FINANCIALS_QUESTIONS

RELATIVE_TOLERANCE = 0.005  # 0.5% — allows for rounding/formatting differences


def get_db_connection():
    return psycopg2.connect(DATABASE_URL)


def fetch_ground_truth(conn, question: dict) -> List[dict]:
    """
    Pulls real value(s) from financial_facts for a given golden-set question.
    Returns a list of {fiscal_year, fiscal_period, ticker, value} dicts —
    a list because some questions (trend/comparison) expect multiple values.
    """
    tickers = question["ticker"] if isinstance(question["ticker"], list) else [question["ticker"]]
    concepts = question["concept"]
    fiscal_period = question["fiscal_period"]
    fiscal_year = question["fiscal_year"]

    results = []
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        for ticker in tickers:
            if fiscal_year is None:
                # "most recent available" — resolve MAX(fiscal_year) for this ticker/period first
                cur.execute(
                    """
                    SELECT MAX(fiscal_year) AS max_year
                    FROM financial_facts
                    WHERE ticker = %s AND fiscal_period = %s AND concept = ANY(%s)
                    """,
                    (ticker, fiscal_period, concepts),
                )
                row = cur.fetchone()
                years_to_query = [row["max_year"]] if row and row["max_year"] else []
            elif isinstance(fiscal_year, list):
                years_to_query = fiscal_year
            else:
                years_to_query = [fiscal_year]

            for year in years_to_query:
                if year is None:
                    continue
                cur.execute(
                    """
                    SELECT ticker, fiscal_year, fiscal_period, concept, value
                    FROM financial_facts
                    WHERE ticker = %s
                      AND fiscal_year = %s
                      AND fiscal_period = %s
                      AND concept = ANY(%s)
                    ORDER BY filed_date DESC
                    LIMIT 1
                    """,
                    (ticker, year, fiscal_period, concepts),
                )
                row = cur.fetchone()
                if row:
                    results.append(dict(row))
    return results


def extract_numbers_from_text(text: str) -> List[Decimal]:
    """
    Pulls out numeric values from an answer string, handling common formats:
    $111,184,000,000 / $111.18 billion / 111184000000 / 3.29 (EPS-style)
    """
    numbers = []

    # $X.XX billion / million / trillion
    for match in re.finditer(
        r"\$?\s*([\d,]+\.?\d*)\s*(trillion|billion|million|thousand)?", text, re.IGNORECASE
    ):
        raw, magnitude = match.groups()
        raw = raw.replace(",", "")
        if not raw or raw == ".":
            continue
        try:
            val = Decimal(raw)
        except Exception:
            continue
        multiplier = {
            "trillion": Decimal("1e12"),
            "billion": Decimal("1e9"),
            "million": Decimal("1e6"),
            "thousand": Decimal("1e3"),
        }.get((magnitude or "").lower(), Decimal("1"))
        val_full = val * multiplier
        # Keep if: has a magnitude word, has a $ sign, is a "large" bare
        # number (>=100, likely a real financial figure), OR is a small
        # decimal with a fractional part (e.g. "23.86" -- EPS-style values
        # are legitimately small and were previously discarded here, which
        # was a checker bug, not an agent error: found via eval on fin_04).
        is_small_decimal = ("." in raw) and (Decimal("0") < val < Decimal("1000"))
        if multiplier != Decimal("1") or "$" in match.group(0) or val >= 100 or is_small_decimal:
            numbers.append(val_full)

    return numbers


def values_match(ground_truth: Decimal, candidates: List[Decimal], tol: float = RELATIVE_TOLERANCE) -> bool:
    gt = abs(ground_truth)
    if gt == 0:
        return any(c == 0 for c in candidates)
    for c in candidates:
        if abs(c - ground_truth) / gt <= tol:
            return True
    return False


def check_multi_value_question(ground_truth_rows: List[dict], candidate_numbers: List[Decimal]) -> bool:
    """
    For questions expecting multiple ground-truth values (trends,
    comparisons), the answer counts as correct if EITHER:
    (a) all individual ground-truth values appear in the answer, OR
    (b) for exactly 2 values, the correctly-computed delta (difference)
        between them appears -- since "how did X change" is a valid
        answer style that states the delta rather than restating both
        raw figures. Found via eval: a fin_07-style answer stated only
        the delta ($26,323,000,000) and was correctly computed, but the
        original checker only looked for the two raw absolute values and
        incorrectly flagged it as a failure.
    """
    all_present = all(
        values_match(Decimal(row["value"]), candidate_numbers) for row in ground_truth_rows
    )
    if all_present:
        return True

    if len(ground_truth_rows) == 2:
        v1 = Decimal(ground_truth_rows[0]["value"])
        v2 = Decimal(ground_truth_rows[1]["value"])
        expected_delta = abs(v1 - v2)
        if values_match(expected_delta, candidate_numbers):
            return True

    return False


def run_checker():
    conn = get_db_connection()
    results_summary = []

    print(f"Running exact-match checker on {len(FINANCIALS_QUESTIONS)} financials questions...\n")

    for q in FINANCIALS_QUESTIONS:
        print(f"[{q['id']}] {q['question']}")
        ground_truth_rows = fetch_ground_truth(conn, q)

        if not ground_truth_rows:
            print("  ⚠ SKIPPED — no ground truth found in DB for this question's params")
            results_summary.append({"id": q["id"], "status": "SKIPPED"})
            print()
            continue

        try:
            primary_ticker = q["ticker"] if isinstance(q["ticker"], str) else q["ticker"][0]
            result = run_query(q["question"], ticker=primary_ticker)
            answer_text = result.answer
        except Exception as e:
            print(f"  ✗ ERROR running agent: {e}")
            results_summary.append({"id": q["id"], "status": "ERROR", "error": str(e)})
            print()
            continue

        candidate_numbers = extract_numbers_from_text(answer_text)
        all_match = check_multi_value_question(ground_truth_rows, candidate_numbers)

        for gt_row in ground_truth_rows:
            gt_value = Decimal(gt_row["value"])
            individually_found = values_match(gt_value, candidate_numbers)
            status_icon = "✓" if individually_found else ("~" if all_match else "✗")
            print(
                f"  {status_icon} {gt_row['ticker']} {gt_row['fiscal_year']}{gt_row['fiscal_period']} "
                f"{gt_row['concept']}: expected {gt_value:,} — "
                f"{'found in answer' if individually_found else ('accepted via delta match' if all_match else 'NOT found in answer')}"
            )

        if not all_match:
            print(f"  Answer text was: {answer_text[:300]}...")
            print(f"  Numbers extracted from answer: {[f'{n:,}' for n in candidate_numbers]}")

        results_summary.append({"id": q["id"], "status": "PASS" if all_match else "FAIL"})
        print()

    conn.close()

    passed = sum(1 for r in results_summary if r["status"] == "PASS")
    failed = sum(1 for r in results_summary if r["status"] == "FAIL")
    errored = sum(1 for r in results_summary if r["status"] == "ERROR")
    skipped = sum(1 for r in results_summary if r["status"] == "SKIPPED")

    print("=" * 50)
    print(f"RESULTS: {passed} passed, {failed} failed, {errored} errored, {skipped} skipped "
          f"(of {len(FINANCIALS_QUESTIONS)} total)")
    print("=" * 50)

    return results_summary


if __name__ == "__main__":
    summary = run_checker()
    # non-zero exit code if anything failed — useful if you later wire this into CI
    if any(r["status"] in ("FAIL", "ERROR") for r in summary):
        sys.exit(1)
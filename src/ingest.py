"""
Ingests data for every ticker in TICKER_UNIVERSE:
1. Company + filing metadata (10-K/10-Q list) -> `companies`, `filings` tables
2. Structured XBRL financial facts (revenue, net income, etc.) -> `financial_facts` table

Does NOT download/chunk the actual filing text yet -- that's chunking.py,
a separate step, since it involves HTML cleaning and is heavier.

Run with: python -m src.ingest
"""
from datetime import datetime, date

from tqdm import tqdm
from sqlalchemy import text

from src.config import TICKER_UNIVERSE, FILINGS_LOOKBACK_YEARS
from src.db import get_engine
from src.edgar_client import (
    get_submissions,
    get_company_facts,
    filter_filings,
    build_filing_url,
)

# XBRL "concepts" we care about for the Financials Agent. Different
# companies sometimes tag revenue under slightly different concept names,
# so we grab several candidates and store whichever ones a given company
# actually reports -- the Financials Agent's text-to-SQL layer can then
# reason over whatever concepts exist per ticker.
CONCEPTS_OF_INTEREST = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "EarningsPerShareDiluted",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "CashAndCashEquivalentsAtCarryingValue",
]


def upsert_company(conn, ticker: str, cik: str, name: str):
    conn.execute(
        text("""
            INSERT INTO companies (ticker, cik, name)
            VALUES (:ticker, :cik, :name)
            ON CONFLICT (ticker) DO UPDATE SET cik = EXCLUDED.cik, name = EXCLUDED.name
        """),
        {"ticker": ticker, "cik": cik, "name": name},
    )


def upsert_filing(conn, ticker: str, filing: dict, source_url: str) -> int:
    result = conn.execute(
        text("""
            INSERT INTO filings (ticker, form_type, filing_date, accession_number, source_url)
            VALUES (:ticker, :form_type, :filing_date, :accession_number, :source_url)
            ON CONFLICT (ticker, accession_number) DO UPDATE SET source_url = EXCLUDED.source_url
            RETURNING id
        """),
        {
            "ticker": ticker,
            "form_type": filing["form"],
            "filing_date": filing["filing_date"],
            "accession_number": filing["accession_number"],
            "source_url": source_url,
        },
    )
    return result.scalar_one()


def upsert_financial_fact(conn, ticker: str, concept: str, unit: str, fact: dict):
    # XBRL facts distinguish "duration" items (income statement lines --
    # have a start+end date) from "instant" items (balance sheet lines --
    # only an end date). We only require 'end' since both types have it.
    period_end = fact.get("end")
    if not period_end:
        return

    fiscal_year = fact.get("fy")
    fiscal_period = fact.get("fp")
    filed_date = fact.get("filed")
    value = fact.get("val")

    if fiscal_year is None or fiscal_period is None or value is None:
        return

    conn.execute(
        text("""
            INSERT INTO financial_facts
                (ticker, concept, unit, value, fiscal_year, fiscal_period, period_end_date, filed_date)
            VALUES
                (:ticker, :concept, :unit, :value, :fiscal_year, :fiscal_period, :period_end_date, :filed_date)
            ON CONFLICT (ticker, concept, fiscal_year, fiscal_period, period_end_date)
            DO UPDATE SET value = EXCLUDED.value, filed_date = EXCLUDED.filed_date
        """),
        {
            "ticker": ticker,
            "concept": concept,
            "unit": unit,
            "value": value,
            "fiscal_year": fiscal_year,
            "fiscal_period": fiscal_period,
            "period_end_date": period_end,
            "filed_date": filed_date,
        },
    )


def _duration_matches_period(fact: dict, fiscal_period: str) -> bool:
    """
    SEC's XBRL companyfacts feed sometimes mislabels comparative-period data.
    A single 10-Q can contain both the current quarter's figure AND the
    prior-year same-quarter figure (for YoY comparison in the filing), and
    both can end up tagged with the SAME fy/fp label (e.g. both tagged
    fy=2026/fp=Q2) even though only one of them actually covers that period.

    We catch this by checking the fact's actual start/end date range against
    what a real quarter or fiscal year should span:
      - Quarterly (Q1-Q4): ~85-95 days
      - Annual (FY): ~355-375 days

    Facts whose actual date range doesn't match their claimed period type
    are dropped -- they're mislabeled comparative data, not the real period.
    """
    start = fact.get("start")
    end = fact.get("end")
    if not start or not end:
        # instant facts (balance sheet items like Assets) only have 'end',
        # no duration to validate -- let those through unconditionally
        return True

    try:
        start_date = datetime.strptime(start, "%Y-%m-%d").date()
        end_date = datetime.strptime(end, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return True  # can't parse -- don't block on this, let other checks handle it

    duration_days = (end_date - start_date).days

    if fiscal_period == "FY":
        return 355 <= duration_days <= 375
    else:
        # Q1-Q4: single-quarter duration only. This deliberately excludes
        # 6-month/9-month YTD cumulative figures that XBRL sometimes also
        # tags with a quarterly fp label -- those aren't the number we want.
        return 80 <= duration_days <= 95


def _is_authoritative_source(form: str, fiscal_period: str) -> bool:
    """
    SEC's XBRL companyfacts feed returns the same underlying figure multiple
    times across different filings' contexts -- e.g. a 10-K reports FY2025
    figures, but later 10-Qs also carry FY2025 as a "prior year comparative"
    column, sometimes tagged with the same fy/fp label despite representing
    a slightly different scope or a restated value.

    To avoid storing conflicting duplicate rows under the same
    (ticker, concept, fiscal_year, fiscal_period), we only trust each
    period type from its authoritative filing:
      - Annual ("FY") figures: only from 10-K
      - Quarterly figures (Q1/Q2/Q3/Q4): only from 10-Q

    This intentionally drops comparative-period data a 10-Q might carry for
    the prior fiscal year -- that's fine, since the 10-K for that year is
    always ingested separately and is the authoritative source for it.
    """
    if fiscal_period == "FY":
        return form == "10-K"
    return form == "10-Q"


def ingest_ticker(engine, ticker: str, cik: str):
    submissions = get_submissions(cik)
    company_name = submissions.get("name", ticker)

    filings = filter_filings(submissions, lookback_years=FILINGS_LOOKBACK_YEARS)

    facts_payload = get_company_facts(cik)
    us_gaap_facts = facts_payload.get("facts", {}).get("us-gaap", {})

    with engine.begin() as conn:
        upsert_company(conn, ticker, cik, company_name)

        for filing in filings:
            source_url = build_filing_url(cik, filing["accession_number"], filing["primary_document"])
            upsert_filing(conn, ticker, filing, source_url)

        facts_written = 0
        facts_skipped_wrong_source = 0
        facts_skipped_stale_comparative = 0

        for concept in CONCEPTS_OF_INTEREST:
            concept_data = us_gaap_facts.get(concept)
            if not concept_data:
                continue

            for unit, fact_list in concept_data.get("units", {}).items():
                # First pass: apply the cheap filters (form type, duration shape)
                # and group survivors by (fy, fp, accession) -- SEC's fy/fp
                # fields are actually document-level metadata (from the
                # filing's DocumentFiscalYearFocus/PeriodFocus), so EVERY fact
                # inside one filing gets the same fy/fp label, including
                # prior-year comparative data shown alongside the current
                # period for YoY comparison. Facts from the same filing
                # sharing a claimed fy/fp are therefore not guaranteed to be
                # the same real period -- we disambiguate by 'accn' (accession
                # number) + keeping only the max 'end' date per group below.
                candidate_groups = {}
                for fact in fact_list:
                    form = fact.get("form")
                    fiscal_period = fact.get("fp")

                    # Only keep facts sourced from 10-K/10-Q (skip other form types
                    # like 8-K exhibits that sometimes appear in this feed).
                    if form not in ("10-K", "10-Q"):
                        continue

                    # Only accept each period type from its authoritative filing,
                    # to avoid conflicting duplicate rows for the same
                    # (ticker, concept, fiscal_year, fiscal_period). See
                    # _is_authoritative_source() docstring for why this matters --
                    # this was a real bug found via eval: AMZN FY2025 'Assets' had
                    # 3 different values under the same fy/fp label before this fix.
                    if not _is_authoritative_source(form, fiscal_period):
                        facts_skipped_wrong_source += 1
                        continue

                    # Duration sanity check: catches YTD/cumulative figures
                    # mistakenly tagged with a single-quarter fp label.
                    if not _duration_matches_period(fact, fiscal_period):
                        facts_skipped_wrong_source += 1
                        continue

                    fiscal_year = fact.get("fy")
                    accn = fact.get("accn", "")
                    group_key = (fiscal_year, fiscal_period, accn)
                    candidate_groups.setdefault(group_key, []).append(fact)

                # Second pass: within each (fy, fp, accn) group, keep only the
                # fact with the MOST RECENT 'end' date. If a group has more
                # than one entry, the earlier-ending one(s) are prior-year
                # comparative data mislabeled with this filing's document-level
                # fy/fp -- not the real period. This was found via eval: AAPL
                # Q2 FY2026 revenue had both the real $111.184B figure and a
                # mislabeled $95.359B prior-year comparative under the same
                # fy=2026/fp=Q2 label, from the same 10-Q (same accn).
                for (fiscal_year, fiscal_period, accn), facts_in_group in candidate_groups.items():
                    if len(facts_in_group) > 1:
                        facts_in_group.sort(key=lambda f: f.get("end", ""), reverse=True)
                        facts_skipped_stale_comparative += len(facts_in_group) - 1

                    fact_to_keep = facts_in_group[0]
                    upsert_financial_fact(conn, ticker, concept, unit, fact_to_keep)
                    facts_written += 1

    return len(filings), facts_written, facts_skipped_wrong_source, facts_skipped_stale_comparative


if __name__ == "__main__":
    engine = get_engine()
    print(f"Ingesting {len(TICKER_UNIVERSE)} tickers: {list(TICKER_UNIVERSE.keys())}\n")

    for ticker, cik in tqdm(TICKER_UNIVERSE.items(), desc="Ingesting tickers"):
        try:
            num_filings, num_facts, num_skipped_source, num_skipped_stale = ingest_ticker(engine, ticker, cik)
            print(
                f"  {ticker}: {num_filings} filings, {num_facts} financial facts ingested "
                f"({num_skipped_source} skipped as non-authoritative source, "
                f"{num_skipped_stale} skipped as stale mislabeled comparative data)"
            )
        except Exception as e:
            print(f"  {ticker}: FAILED -- {e}")

    print("\nIngestion complete.")
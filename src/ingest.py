"""
Ingests data for every ticker in TICKER_UNIVERSE:
1. Company + filing metadata (10-K/10-Q list) -> `companies`, `filings` tables
2. Structured XBRL financial facts (revenue, net income, etc.) -> `financial_facts` table

Does NOT download/chunk the actual filing text yet -- that's chunking.py,
a separate step, since it involves HTML cleaning and is heavier.

Run with: python -m src.ingest
"""
from datetime import datetime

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
        for concept in CONCEPTS_OF_INTEREST:
            concept_data = us_gaap_facts.get(concept)
            if not concept_data:
                continue
            for unit, fact_list in concept_data.get("units", {}).items():
                for fact in fact_list:
                    # Only keep facts sourced from 10-K/10-Q (skip other form types
                    # like 8-K exhibits that sometimes appear in this feed).
                    if fact.get("form") not in ("10-K", "10-Q"):
                        continue
                    upsert_financial_fact(conn, ticker, concept, unit, fact)
                    facts_written += 1

    return len(filings), facts_written


if __name__ == "__main__":
    engine = get_engine()
    print(f"Ingesting {len(TICKER_UNIVERSE)} tickers: {list(TICKER_UNIVERSE.keys())}\n")

    for ticker, cik in tqdm(TICKER_UNIVERSE.items(), desc="Ingesting tickers"):
        try:
            num_filings, num_facts = ingest_ticker(engine, ticker, cik)
            print(f"  {ticker}: {num_filings} filings, {num_facts} financial facts ingested")
        except Exception as e:
            print(f"  {ticker}: FAILED -- {e}")

    print("\nIngestion complete.")
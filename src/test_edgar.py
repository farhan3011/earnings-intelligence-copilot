"""
Quick sanity check -- run this FIRST, before building anything else,
to confirm the EDGAR client actually works from your machine.

Run with: python -m src.test_edgar
"""
from src.config import TICKER_UNIVERSE, FILINGS_LOOKBACK_YEARS
from src.edgar_client import get_submissions, filter_filings, build_filing_url, get_company_facts

if __name__ == "__main__":
    ticker = "AAPL"
    cik = TICKER_UNIVERSE[ticker]

    print(f"Fetching submissions for {ticker} (CIK {cik})...")
    submissions = get_submissions(cik)
    print(f"Company name on file: {submissions.get('name')}")

    filings = filter_filings(submissions, lookback_years=FILINGS_LOOKBACK_YEARS)
    print(f"\nFound {len(filings)} 10-K/10-Q filings in the last {FILINGS_LOOKBACK_YEARS} years:")
    for f in filings[:5]:
        url = build_filing_url(cik, f["accession_number"], f["primary_document"])
        print(f"  {f['form']} filed {f['filing_date']} -> {url}")

    print("\nFetching XBRL company facts (structured financials)...")
    facts = get_company_facts(cik)
    revenue_tags = [k for k in facts.get("facts", {}).get("us-gaap", {}).keys() if "Revenue" in k]
    print(f"Revenue-related XBRL tags available: {revenue_tags[:5]}")

    print("\nIf you see filings and revenue tags above, the EDGAR client works. Proceed to ingest.py.")

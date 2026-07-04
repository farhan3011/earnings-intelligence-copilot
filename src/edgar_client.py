"""
Thin client around SEC EDGAR's public APIs.

Two endpoints matter for us:
1. Submissions API  -> list of a company's filings (10-K, 10-Q, etc.)
2. XBRL Company Facts API -> structured financial data (revenue, net income, etc.)
   pulled directly from the company's tagged XBRL data. This is our
   ground-truth numeric source for the Financials Agent later.

SEC EDGAR requires a descriptive User-Agent header on every request
(name + email) -- this is their fair-access policy, not optional.
Docs: https://www.sec.gov/os/webmaster-faq#developers
"""
import time
import requests

from src.config import SEC_USER_AGENT

BASE_HEADERS = {"User-Agent": SEC_USER_AGENT}

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
FILING_DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik_no_zeros}/{accession_no_dashes}/{filename}"

# EDGAR asks for <=10 requests/second; we stay well under that.
REQUEST_DELAY_SECONDS = 0.3

# Without an explicit timeout, a stalled connection hangs forever instead
# of failing fast -- always set one on network calls.
REQUEST_TIMEOUT_SECONDS = 15


def _get(url: str) -> dict:
    resp = requests.get(url, headers=BASE_HEADERS, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    time.sleep(REQUEST_DELAY_SECONDS)
    return resp.json()


def get_submissions(cik: str) -> dict:
    """
    Returns the full submissions history for a company, including
    a list of recent filings (form type, accession number, filing date, etc.)
    """
    return _get(SUBMISSIONS_URL.format(cik=cik))


def get_company_facts(cik: str) -> dict:
    """
    Returns all XBRL-tagged financial facts EDGAR has for this company --
    e.g. us-gaap:Revenues, us-gaap:NetIncomeLoss, each with a time series
    of reported values per fiscal period. This is our structured,
    ground-truth financial data source.
    """
    return _get(COMPANY_FACTS_URL.format(cik=cik))


def filter_filings(submissions: dict, form_types=("10-K", "10-Q"), lookback_years=2) -> list[dict]:
    """
    Filters the submissions payload down to recent 10-K/10-Q filings,
    returning the fields we need to locate and download each document.
    """
    recent = submissions["filings"]["recent"]
    n = len(recent["accessionNumber"])
    cutoff_year = int(recent["filingDate"][0][:4]) - lookback_years if n else 0

    results = []
    for i in range(n):
        form = recent["form"][i]
        filing_date = recent["filingDate"][i]
        if form in form_types and int(filing_date[:4]) >= cutoff_year:
            results.append({
                "form": form,
                "filing_date": filing_date,
                "accession_number": recent["accessionNumber"][i],
                "primary_document": recent["primaryDocument"][i],
            })
    return results


def build_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    """
    Constructs the direct URL to the primary filing document (usually an .htm file).
    """
    cik_no_zeros = str(int(cik))
    accession_no_dashes = accession_number.replace("-", "")
    return FILING_DOC_URL.format(
        cik_no_zeros=cik_no_zeros,
        accession_no_dashes=accession_no_dashes,
        filename=primary_document,
    )


def fetch_filing_text(url: str) -> str:
    """
    Downloads the raw HTML of a filing document. Text extraction/cleaning
    happens in chunking.py -- we keep this function single-purpose.
    """
    resp = requests.get(url, headers=BASE_HEADERS, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    time.sleep(REQUEST_DELAY_SECONDS)
    return resp.text
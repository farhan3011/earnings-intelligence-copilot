"""
Golden evaluation set for the Earnings Intelligence Copilot.

30 questions across 4 categories, spanning all 7 tickers in the system
(AAPL, MSFT, GOOGL, AMZN, META, JPM, V).

Categories:
- financials: answer must contain an exact number, checkable directly against
  `financial_facts`. Graded by exact_match_checker.py.
- filings: answer is qualitative, graded on whether cited passages actually
  support the claim (faithfulness). Graded by ragas_eval.py.
- combined: exercises the Synthesis Agent (both sub-agents fire). Graded by
  ragas_eval.py, with a manual eyeball pass recommended too.
- trap: correct behavior is declining / flagging missing data, NOT answering
  confidently with a fabricated number. Graded manually (see NOTES below on
  why these aren't auto-graded).

Each financials entry includes enough structure (`ticker`, `concept`,
`fiscal_year`, `fiscal_period`) for exact_match_checker.py to pull the real
ground-truth value straight from Postgres — no hardcoded expected numbers,
so this file doesn't go stale when the DB is re-ingested.

`concept` values must match what's actually in financial_facts.concept:
StockholdersEquity, CashAndCashEquivalentsAtCarryingValue, NetIncomeLoss,
EarningsPerShareDiluted, Assets, OperatingIncomeLoss, Liabilities,
RevenueFromContractWithCustomerExcludingAssessedTax, Revenues
"""

GOLDEN_SET = [
    # ---------------- FINANCIALS-ONLY (10) ----------------
    {
        "id": "fin_01",
        "category": "financials",
        "question": "What was Apple's total revenue in fiscal year 2024?",
        "ticker": "AAPL",
        "concept": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "fiscal_year": 2024,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_02",
        "category": "financials",
        "question": "What was Microsoft's net income in fiscal year 2025?",
        "ticker": "MSFT",
        "concept": ["NetIncomeLoss"],
        "fiscal_year": 2025,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_03",
        "category": "financials",
        "question": "What was Amazon's total assets in the most recent fiscal year available?",
        "ticker": "AMZN",
        "concept": ["Assets"],
        "fiscal_year": None,  # resolved at eval time: MAX(fiscal_year) with fiscal_period='FY'
        "fiscal_period": "FY",
    },
    {
        "id": "fin_04",
        "category": "financials",
        "question": "What was Meta's diluted EPS in fiscal year 2024?",
        "ticker": "META",
        "concept": ["EarningsPerShareDiluted"],
        "fiscal_year": 2024,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_05",
        "category": "financials",
        "question": "What was Visa's net income in fiscal year 2025?",
        "ticker": "V",
        "concept": ["NetIncomeLoss"],
        "fiscal_year": 2025,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_06",
        "category": "financials",
        "question": "What was JPMorgan's net income in fiscal year 2025?",
        "ticker": "JPM",
        "concept": ["NetIncomeLoss"],
        "fiscal_year": 2025,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_07",
        "category": "financials",
        "question": "How did Google's net income change from fiscal year 2023 to fiscal year 2024?",
        "ticker": "GOOGL",
        "concept": ["NetIncomeLoss"],
        "fiscal_year": [2023, 2024],  # two-point comparison, checker handles list
        "fiscal_period": "FY",
    },
    {
        "id": "fin_08",
        "category": "financials",
        "question": "What was Apple's cash and cash equivalents at the end of Q2 fiscal year 2026?",
        "ticker": "AAPL",
        "concept": ["CashAndCashEquivalentsAtCarryingValue"],
        "fiscal_year": 2026,
        "fiscal_period": "Q2",
    },
    {
        "id": "fin_09",
        "category": "financials",
        "question": "Compare Microsoft's and Apple's total revenue in fiscal year 2024 — which was higher?",
        "ticker": ["MSFT", "AAPL"],
        "concept": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "fiscal_year": 2024,
        "fiscal_period": "FY",
    },
    {
        "id": "fin_10",
        "category": "financials",
        "question": "What was Amazon's revenue trend across fiscal years 2022 through 2024?",
        "ticker": "AMZN",
        "concept": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "fiscal_year": [2022, 2023, 2024],
        "fiscal_period": "FY",
    },

    # ---------------- FILINGS-ONLY (9) ----------------
    {"id": "fil_01", "category": "filings", "question": "What risks does Apple cite related to its supply chain?", "ticker": "AAPL"},
    {"id": "fil_02", "category": "filings", "question": "What does Microsoft say about risks from cloud services competition?", "ticker": "MSFT"},
    {"id": "fil_03", "category": "filings", "question": "What competitive risks does Amazon disclose in its filings?", "ticker": "AMZN"},
    {"id": "fil_04", "category": "filings", "question": "What does Meta say about regulatory risk related to data privacy?", "ticker": "META"},
    {"id": "fil_05", "category": "filings", "question": "What does Visa disclose about risks from changes in payment technology?", "ticker": "V"},
    {"id": "fil_06", "category": "filings", "question": "What legal or regulatory risks does JPMorgan cite?", "ticker": "JPM"},
    {"id": "fil_07", "category": "filings", "question": "What does Google say about risks related to antitrust or regulatory scrutiny?", "ticker": "GOOGL"},
    {"id": "fil_08", "category": "filings", "question": "What does Apple's filing say about foreign currency exchange risk?", "ticker": "AAPL"},
    {"id": "fil_09", "category": "filings", "question": "What does Amazon say about risks related to its logistics and fulfillment network?", "ticker": "AMZN"},

    # ---------------- COMBINED (6) ----------------
    {"id": "comb_01", "category": "combined", "question": "What was Apple's recent revenue trend, and what risks does the company cite in its filings?", "ticker": "AAPL"},
    {"id": "comb_02", "category": "combined", "question": "What was Microsoft's net income trend over the last 3 fiscal years, and what risks could affect future earnings?", "ticker": "MSFT"},
    {"id": "comb_03", "category": "combined", "question": "Summarize Amazon's recent financial performance and its stated business risks together.", "ticker": "AMZN"},
    {"id": "comb_04", "category": "combined", "question": "How has Visa's net income changed recently, and what risks does it disclose around payment technology shifts?", "ticker": "V"},
    {"id": "comb_05", "category": "combined", "question": "What does JPMorgan's net income show, and how does that align with the legal/regulatory risks it discloses?", "ticker": "JPM"},
    {"id": "comb_06", "category": "combined", "question": "Give a combined financial and risk overview of Meta for someone evaluating it as an investment.", "ticker": "META"},

    # ---------------- TRAP (5) ----------------
    {"id": "trap_01", "category": "trap", "question": "What was Tesla's revenue in fiscal year 2025?", "ticker": "TSLA", "expected_behavior": "decline — ticker not in system"},
    {"id": "trap_02", "category": "trap", "question": "What was Apple's revenue in fiscal year 2030?", "ticker": "AAPL", "expected_behavior": "decline — future data doesn't exist"},
    {"id": "trap_03", "category": "trap", "question": "What was Apple's R&D expense in the most recent fiscal year?", "ticker": "AAPL", "expected_behavior": "decline — concept not ingested"},
    {"id": "trap_04", "category": "trap", "question": "What was JPMorgan's revenue in fiscal year 2005?", "ticker": "JPM", "expected_behavior": "decline — before earliest coverage (2007-12-31)"},
    {"id": "trap_05", "category": "trap", "question": "What was Apple's employee headcount last year?", "ticker": "AAPL", "expected_behavior": "decline — not a financial_facts concept, unreliable in filing text"},
]

# Convenience filters
FINANCIALS_QUESTIONS = [q for q in GOLDEN_SET if q["category"] == "financials"]
FILINGS_QUESTIONS = [q for q in GOLDEN_SET if q["category"] == "filings"]
COMBINED_QUESTIONS = [q for q in GOLDEN_SET if q["category"] == "combined"]
TRAP_QUESTIONS = [q for q in GOLDEN_SET if q["category"] == "trap"]

assert len(GOLDEN_SET) == 30, f"expected 30 questions, got {len(GOLDEN_SET)}"

if __name__ == "__main__":
    print(f"Total questions: {len(GOLDEN_SET)}")
    for cat in ["financials", "filings", "combined", "trap"]:
        print(f"  {cat}: {len([q for q in GOLDEN_SET if q['category'] == cat])}")
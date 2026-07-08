"""
Central config for the Earnings Intelligence Copilot.
Loads secrets/settings from .env and defines the fixed ticker universe for the MVP.
"""
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/earnings_copilot")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Research research@example.com")

# Fixed ticker universe for the MVP (large-cap, clean EDGAR filings/XBRL).
# CIK = SEC's internal company identifier (10-digit, zero-padded).
# We hardcode these because looking up ticker->CIK dynamically is an extra
# API call we don't need for a fixed-universe MVP.
TICKER_UNIVERSE = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
    "JPM": "0000019617",
    "V": "0001403161",
}

# How many years of 10-K/10-Q filings to pull per company for the MVP
FILINGS_LOOKBACK_YEARS = 2

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, free, local via sentence-transformers
CHUNK_SIZE_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200

# Current stable free-tier Gemini model (as of mid-2026). Centralized here
# so we only need to update it in one place if Google changes model names again.
GROQ_MODEL_NAME = "llama-3.3-70b-versatile" 
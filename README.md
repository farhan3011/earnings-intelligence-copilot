# Earnings Intelligence Copilot

A multi-agent LLM system that answers analyst-style questions about public companies by grounding answers in real SEC filings and structured financial data — not just an LLM's guess.

## What it does

Ask a question like *"How has Apple's revenue trended over the last two fiscal years?"* and get back a cited answer that combines:
- **Retrieval-augmented generation (RAG)** over the company's actual 10-K/10-Q filing text
- **Text-to-SQL** over structured financial data pulled directly from SEC XBRL filings (real numbers, not LLM-hallucinated ones)

## Why this exists

Analysts currently do this cross-referencing by hand — reading filings, pulling numbers, checking they agree. This automates the first pass, with every claim traceable back to its source.

## Status

🚧 Work in progress — MVP build in progress.

**Currently built:**
- [x] SEC EDGAR ingestion client (filings + XBRL structured financials)
- [x] Postgres + pgvector schema
- [x] Data ingestion pipeline (7 tickers: AAPL, MSFT, GOOGL, AMZN, META, JPM, V)
- [x] Filing text chunking + embedding pipeline
- [ ] Filings Agent (RAG)
- [ ] Financials Agent (text-to-SQL)
- [ ] Synthesis Agent + LangGraph orchestration
- [ ] Eval harness (RAGAS + custom numeric-grounding checks)

## Tech stack

LangGraph · pgvector · Gemini API · sentence-transformers · FastAPI · PostgreSQL

## Setup

See [SETUP.md](./SETUP.md) for local development instructions.

## Data sources

All data comes from [SEC EDGAR](https://www.sec.gov/edgar) — free, public, and official.

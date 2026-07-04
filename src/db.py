"""
Database schema for the Earnings Intelligence Copilot.

Two categories of tables:
1. filing_chunks -- chunked + embedded filing text, used by the Filings
   Agent for RAG retrieval via pgvector similarity search.
2. financial_facts -- structured XBRL financial data (revenue, net income,
   etc.), used by the Financials Agent for text-to-SQL queries. This is
   our numeric ground truth -- the LLM never guesses these numbers, it
   only writes SQL to look them up.

Run this file directly to (re)create all tables:
    python -m src.db
"""
from sqlalchemy import create_engine, text

from src.config import DATABASE_URL, EMBEDDING_MODEL_NAME

# all-MiniLM-L6-v2 produces 384-dimensional embeddings. If you change
# EMBEDDING_MODEL_NAME in config.py to a different model, update this
# to match that model's output dimension, or the vector column will
# silently store the wrong shape.
EMBEDDING_DIM = 384

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    ticker      TEXT PRIMARY KEY,
    cik         TEXT NOT NULL,
    name        TEXT
);

CREATE TABLE IF NOT EXISTS filings (
    id              SERIAL PRIMARY KEY,
    ticker          TEXT NOT NULL REFERENCES companies(ticker),
    form_type       TEXT NOT NULL,          -- '10-K' or '10-Q'
    filing_date     DATE NOT NULL,
    accession_number TEXT NOT NULL,
    source_url      TEXT NOT NULL,
    UNIQUE (ticker, accession_number)
);

CREATE TABLE IF NOT EXISTS filing_chunks (
    id              SERIAL PRIMARY KEY,
    filing_id       INTEGER NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    chunk_text      TEXT NOT NULL,
    embedding       vector({EMBEDDING_DIM}),
    UNIQUE (filing_id, chunk_index)
);

-- ivfflat index speeds up nearest-neighbor search once we have enough
-- rows -- harmless to create early, it just won't do much until the table
-- has meaningful data volume.
CREATE INDEX IF NOT EXISTS filing_chunks_embedding_idx
    ON filing_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE TABLE IF NOT EXISTS financial_facts (
    id              SERIAL PRIMARY KEY,
    ticker          TEXT NOT NULL REFERENCES companies(ticker),
    concept         TEXT NOT NULL,      -- e.g. 'Revenues', 'NetIncomeLoss'
    unit            TEXT NOT NULL,      -- e.g. 'USD'
    value           NUMERIC NOT NULL,
    fiscal_year     INTEGER NOT NULL,
    fiscal_period   TEXT NOT NULL,      -- 'Q1', 'Q2', 'Q3', 'FY'
    period_end_date DATE NOT NULL,
    filed_date      DATE,
    UNIQUE (ticker, concept, fiscal_year, fiscal_period, period_end_date)
);
"""


def get_engine():
    return create_engine(DATABASE_URL)


def create_schema():
    engine = get_engine()
    with engine.begin() as conn:
        for statement in SCHEMA_SQL.split(";"):
            statement = statement.strip()
            # Skip empty fragments and fragments that are only comment lines
            # (defensive: protects against a stray ';' inside a SQL comment
            # breaking this naive split-on-semicolon approach)
            lines = [l.strip() for l in statement.splitlines()]
            meaningful_lines = [l for l in lines if l and not l.startswith("--")]
            if meaningful_lines:
                conn.execute(text(statement))
    print("Schema created successfully.")


if __name__ == "__main__":
    create_schema()
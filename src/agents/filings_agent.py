"""
Filings Agent -- answers questions by retrieving relevant chunks of
SEC filing text (via pgvector similarity search) and asking the LLM to
answer using only that retrieved context, with citations back to the
source filing.

This is the "R" and "G" of RAG: Retrieve relevant chunks, then Generate
a grounded answer from them.

Usage:
    from src.agents.filings_agent import answer_from_filings
    result = answer_from_filings("What risks does Apple mention around supply chain?", ticker="AAPL")
"""
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.config import EMBEDDING_MODEL_NAME
from src.db import get_engine
from src.embedding_utils import embedding_to_pgvector_literal
from src.groq_client import generate

# Loaded once per process, not per call -- loading the model is the
# expensive part, encoding a single short query afterward is cheap.
_embedding_model = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def retrieve_chunks(question: str, ticker: str | None = None, top_k: int = 5) -> list[dict]:
    """
    Embeds the question and finds the top_k most similar filing chunks
    via pgvector cosine distance search. If ticker is given, restricts
    the search to that company's filings only.
    """
    model = _get_embedding_model()
    query_embedding = model.encode([question])[0]
    query_literal = embedding_to_pgvector_literal(query_embedding)

    engine = get_engine()
    ticker_filter = "AND f.ticker = :ticker" if ticker else ""

    # Filter by ticker FIRST (in the subquery), then compute distance only
    # on that smaller subset. This avoids a real gotcha with the ivfflat
    # index: if we filtered AFTER an approximate nearest-neighbor search,
    # the index might only check a handful of partitions, miss every row
    # for the given ticker entirely, and silently return zero results --
    # even though matching rows exist. At our data volume (thousands of
    # rows, not millions), computing exact distance on the pre-filtered
    # subset is both correct and fast, so we sidestep the ANN index here.
    # MATERIALIZED forces Postgres to fully compute the filtered subset
    # as a separate step before applying ORDER BY/LIMIT. Without this,
    # the query planner can silently rewrite the query to push the
    # ivfflat approximate-search index scan underneath the ticker filter
    # anyway -- reintroducing the exact bug we're trying to avoid, just
    # one level deeper (a plain subquery boundary isn't a strong enough
    # "fence" to stop this optimization).
    query = text(f"""
        WITH filtered AS MATERIALIZED (
            SELECT
                fc.chunk_text,
                f.ticker,
                f.form_type,
                f.filing_date,
                f.source_url,
                fc.embedding
            FROM filing_chunks fc
            JOIN filings f ON fc.filing_id = f.id
            WHERE 1=1 {ticker_filter}
        )
        SELECT
            chunk_text, ticker, form_type, filing_date, source_url,
            embedding <=> CAST(:query_embedding AS vector) AS distance
        FROM filtered
        ORDER BY distance ASC
        LIMIT :top_k
    """)

    params = {"query_embedding": query_literal, "top_k": top_k}
    if ticker:
        params["ticker"] = ticker

    with engine.connect() as conn:
        rows = conn.execute(query, params).mappings().all()

    return [dict(row) for row in rows]


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Constructs the prompt sent to the LLM: the question, plus numbered
    context passages, with explicit instructions to only answer from
    the given context and to cite which passage(s) support each claim.

    Each chunk is truncated to MAX_CHUNK_CHARS_IN_PROMPT before inclusion.
    This is a real constraint, not cosmetic: Groq's llama-3.3-70b-versatile
    free tier caps requests at 12,000 tokens/minute (TPM), and some
    tickers (confirmed: META, AMZN) retrieve chunks large enough that
    5 uncapped chunks alone can exceed that limit, causing a 413 on
    every single query for that ticker -- not just in eval, in production
    too.
    """
    MAX_CHUNK_CHARS_IN_PROMPT = 1500

    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        truncated_text = chunk['chunk_text'][:MAX_CHUNK_CHARS_IN_PROMPT]
        context_blocks.append(
            f"[Passage {i}] (Source: {chunk['ticker']} {chunk['form_type']} filed {chunk['filing_date']})\n"
            f"{truncated_text}"
        )
    context_text = "\n\n".join(context_blocks)

    return f"""You are a financial analyst assistant. Answer the question using ONLY the passages below.
If the passages don't contain enough information to answer, say so explicitly -- do not use outside knowledge.
When you make a claim, cite the passage number(s) that support it, like [Passage 1].

CONTEXT PASSAGES:
{context_text}

QUESTION: {question}

ANSWER (with passage citations):"""


def answer_from_filings(question: str, ticker: str | None = None, top_k: int = 5) -> dict:
    """
    Full pipeline: retrieve relevant chunks, build a grounded prompt,
    call the LLM, and return the answer alongside the sources used --
    so the citation can be verified against real source_urls, not just
    trusted blindly.
    """
    chunks = retrieve_chunks(question, ticker=ticker, top_k=top_k)

    if not chunks:
        return {
            "answer": "No relevant filing content found for this query.",
            "sources": [],
            "contexts": [],
        }

    prompt = build_prompt(question, chunks)
    answer_text = generate(prompt)

    sources = [
        {
            "ticker": c["ticker"],
            "form_type": c["form_type"],
            "filing_date": str(c["filing_date"]),
            "source_url": c["source_url"],
        }
        for c in chunks
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "contexts": [c["chunk_text"] for c in chunks],  # raw retrieved text, needed for RAGAS scoring
    }


if __name__ == "__main__":
    # Quick manual test -- run with: python -m src.agents.filings_agent
    result = answer_from_filings(
        "What does the company say about risks to its business?",
        ticker="AAPL",
    )
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  {s['ticker']} {s['form_type']} ({s['filing_date']}) -> {s['source_url']}")
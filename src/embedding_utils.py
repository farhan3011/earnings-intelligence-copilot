"""
Small shared helpers used by both the ingestion pipeline (chunking.py)
and the retrieval side (agents/filings_agent.py) -- kept in one place so
the embedding format logic can't drift between the write path and the
read path.
"""


def embedding_to_pgvector_literal(embedding) -> str:
    """
    Converts a numpy/list embedding into the string format Postgres'
    vector type expects for a literal cast, e.g. '[0.1,0.2,0.3]'.
    """
    return "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"
"""
Downloads each filing's HTML, extracts clean text, splits it into
overlapping chunks, embeds each chunk, and stores the result in
`filing_chunks` for later RAG retrieval.

This is the heaviest step in Week 1 -- filings are long (a 10-K can run
to hundreds of pages of extracted text) and each chunk needs an embedding
computed locally. Expect this to take a while across all tickers.

Run with: python -m src.chunking
"""
from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
from tqdm import tqdm

from src.config import EMBEDDING_MODEL_NAME, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS
from src.db import get_engine
from src.edgar_client import fetch_filing_text

# Safety cap: some filings (especially 10-Ks with lots of exhibits) can
# produce an unreasonable number of chunks. Capping keeps the MVP's
# runtime and embedding volume predictable. Increase later if needed.
MAX_CHUNKS_PER_FILING = 150


def html_to_clean_text(html: str) -> str:
    """
    Strips SEC filing HTML down to plain text. SEC filings are messy --
    lots of inline styling, tables, and script/style tags we don't want.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove elements that never contain meaningful prose
    for tag in soup(["script", "style", "head", "table"]):
        tag.decompose()

    text_content = soup.get_text(separator=" ")
    # Collapse repeated whitespace/newlines that HTML->text conversion leaves behind
    text_content = " ".join(text_content.split())
    return text_content


def chunk_text(text_content: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text into overlapping fixed-size chunks. Overlap helps avoid
    losing context at chunk boundaries (e.g. a sentence split awkwardly
    across two chunks still has a decent chance of being fully captured
    in at least one of them).
    """
    chunks = []
    start = 0
    text_len = len(text_content)
    while start < text_len:
        end = start + chunk_size
        chunks.append(text_content[start:end])
        start += chunk_size - overlap
    return chunks


def embedding_to_pgvector_literal(embedding) -> str:
    """
    Converts a numpy/list embedding into the string format Postgres'
    vector type expects for a literal cast, e.g. '[0.1,0.2,0.3]'.
    """
    return "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"


def process_filing(engine, model, filing_row):
    filing_id, ticker, source_url = filing_row

    try:
        html = fetch_filing_text(source_url)
    except Exception as e:
        print(f"    Failed to fetch {ticker} filing {filing_id}: {e}")
        return 0

    clean_text = html_to_clean_text(html)
    if len(clean_text) < 200:
        # Suspiciously short -- likely an unexpected page format, skip it
        print(f"    Skipping filing {filing_id} ({ticker}): extracted text too short ({len(clean_text)} chars)")
        return 0

    chunks = chunk_text(clean_text, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)[:MAX_CHUNKS_PER_FILING]

    embeddings = model.encode(chunks, show_progress_bar=False)

    with engine.begin() as conn:
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            conn.execute(
                text("""
                    INSERT INTO filing_chunks (filing_id, chunk_index, chunk_text, embedding)
                    VALUES (:filing_id, :chunk_index, :chunk_text, CAST(:embedding AS vector))
                    ON CONFLICT (filing_id, chunk_index)
                    DO UPDATE SET chunk_text = EXCLUDED.chunk_text, embedding = EXCLUDED.embedding
                """),
                {
                    "filing_id": filing_id,
                    "chunk_index": idx,
                    "chunk_text": chunk,
                    "embedding": embedding_to_pgvector_literal(embedding),
                },
            )

    return len(chunks)


if __name__ == "__main__":
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} (first run downloads it, ~90MB)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    engine = get_engine()
    with engine.connect() as conn:
        filing_rows = conn.execute(
            text("SELECT id, ticker, source_url FROM filings ORDER BY ticker, filing_date DESC")
        ).fetchall()

    print(f"\nProcessing {len(filing_rows)} filings...\n")

    total_chunks = 0
    for row in tqdm(filing_rows, desc="Chunking + embedding filings"):
        num_chunks = process_filing(engine, model, row)
        total_chunks += num_chunks

    print(f"\nDone. {total_chunks} total chunks embedded and stored across {len(filing_rows)} filings.")
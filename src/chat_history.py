"""
Chat history persistence for the Streamlit demo app.

Two tables, kept separate from db.py's core RAG/financials schema since
this is app-layer state (conversations a user has with the system), not
part of the underlying data model the agents operate on:

- conversations: one row per chat session (title, timestamps)
- messages: one row per turn (user question or assistant answer), with a
  JSONB metadata column holding whatever's useful to show in the UI later
  (SQL used, filing citations, financial citations, coverage flags, or
  error details for a failed turn) without needing a rigid schema for it.

Run once against a fresh database (after src/db.py's create_schema()):
    python -m src.chat_history
"""
import json

from sqlalchemy import text

from src.db import get_engine

CHAT_HISTORY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id              SERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    ticker          TEXT,
    metadata        JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS messages_conversation_id_idx ON messages(conversation_id);
"""


def create_chat_history_schema():
    engine = get_engine()
    with engine.begin() as conn:
        for statement in CHAT_HISTORY_SCHEMA_SQL.split(";"):
            statement = statement.strip()
            if statement:
                conn.execute(text(statement))
    print("Chat history schema created successfully.")


def create_conversation(title: str | None = None) -> str:
    """Creates a new conversation, returns its id as a string."""
    engine = get_engine()
    with engine.begin() as conn:
        result = conn.execute(
            text("INSERT INTO conversations (title) VALUES (:title) RETURNING id"),
            {"title": title},
        )
        return str(result.scalar())


def update_conversation_title(conversation_id: str, title: str) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE conversations SET title = :title, updated_at = now() WHERE id = :id"),
            {"title": title, "id": conversation_id},
        )


def touch_conversation(conversation_id: str) -> None:
    """Bumps updated_at so the sidebar's most-recently-active ordering stays accurate."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE conversations SET updated_at = now() WHERE id = :id"),
            {"id": conversation_id},
        )


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    ticker: str | None = None,
    metadata: dict | None = None,
) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO messages (conversation_id, role, content, ticker, metadata)
                VALUES (:conversation_id, :role, :content, :ticker, CAST(:metadata AS JSONB))
            """),
            {
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "ticker": ticker,
                "metadata": json.dumps(metadata) if metadata is not None else None,
            },
        )
    touch_conversation(conversation_id)


def list_conversations(limit: int = 50) -> list[dict]:
    """Most recently active conversations first."""
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT id, title, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC
                LIMIT :limit
            """),
            {"limit": limit},
        ).mappings().all()
    return [dict(r) for r in rows]


def get_messages(conversation_id: str) -> list[dict]:
    """All messages in a conversation, oldest first."""
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT role, content, ticker, metadata, created_at
                FROM messages
                WHERE conversation_id = :id
                ORDER BY id ASC
            """),
            {"id": conversation_id},
        ).mappings().all()
    # metadata comes back pre-deserialized to a dict by psycopg2's default
    # JSONB adapter in the normal case, but this is defensive against it
    # coming back as a raw string in some driver/version configurations.
    results = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("metadata"), str):
            try:
                d["metadata"] = json.loads(d["metadata"])
            except (json.JSONDecodeError, TypeError):
                pass
        results.append(d)
    return results


def delete_conversation(conversation_id: str) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM conversations WHERE id = :id"), {"id": conversation_id})


if __name__ == "__main__":
    create_chat_history_schema()
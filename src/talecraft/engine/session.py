"""Session persistence (Postgres JSONB)."""

import json

from talecraft.engine.state import GameState
from talecraft.retrieval.store import get_conn

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    book TEXT NOT NULL,
    state JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def ensure_schema() -> None:
    with get_conn() as conn:
        conn.execute(SCHEMA)


def save_session(state: GameState) -> None:
    ensure_schema()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, book, state, updated_at)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (session_id)
            DO UPDATE SET state = EXCLUDED.state, updated_at = now()
            """,
            (state.session_id, state.book, state.model_dump_json()),
        )


def load_session(session_id: str) -> GameState | None:
    ensure_schema()
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT state FROM sessions WHERE session_id = %s", (session_id,))
        row = cur.fetchone()
    if row is None:
        return None
    raw = row[0]
    return GameState.model_validate(raw if isinstance(raw, dict) else json.loads(raw))

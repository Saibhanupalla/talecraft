"""Postgres/pgvector chunk store.

One table holds every retrievable chunk with metadata columns used for scoping:
- kind: 'passage' (book text), 'event' (timeline), 'character', 'location' (world bible cards)
- chapter / timeline_index: the player's current position gates what is retrievable
- characters: canonical names attached to the chunk (participants + witnesses for events)
- is_secret: secret events are only retrievable by characters who were there
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from talecraft.config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    book TEXT NOT NULL,
    kind TEXT NOT NULL,
    chapter INT NOT NULL DEFAULT 0,
    timeline_index INT NOT NULL DEFAULT -1,
    characters TEXT[] NOT NULL DEFAULT '{}',
    is_secret BOOLEAN NOT NULL DEFAULT FALSE,
    content TEXT NOT NULL,
    embedding vector(%(dim)s) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_book_kind_chapter ON chunks (book, kind, chapter);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


@dataclass
class Chunk:
    kind: str
    content: str
    chapter: int = 0
    timeline_index: int = -1
    characters: list[str] = field(default_factory=list)
    is_secret: bool = False


@dataclass
class Hit:
    kind: str
    content: str
    chapter: int
    timeline_index: int
    characters: list[str]
    is_secret: bool
    distance: float


@lru_cache
def _conninfo() -> str:
    return settings().database_url


def get_conn() -> psycopg.Connection:
    conn = psycopg.connect(_conninfo())
    # register_vector looks up the vector type's OID, so on a fresh database the
    # extension must exist (and be committed) before registration.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def ensure_schema() -> None:
    with get_conn() as conn:
        conn.execute(SCHEMA % {"dim": settings().embedding_dim})


def replace_book(book: str, chunks: Iterable[tuple[Chunk, list[float]]]) -> int:
    """Delete and re-insert all chunks for a book. Returns inserted count."""
    ensure_schema()
    n = 0
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE book = %s", (book,))
        for chunk, embedding in chunks:
            cur.execute(
                """
                INSERT INTO chunks
                    (book, kind, chapter, timeline_index, characters, is_secret, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    book,
                    chunk.kind,
                    chunk.chapter,
                    chunk.timeline_index,
                    chunk.characters,
                    chunk.is_secret,
                    chunk.content,
                    embedding,
                ),
            )
            n += 1
    return n


def search(
    book: str,
    query_embedding: list[float],
    *,
    kinds: list[str] | None = None,
    max_chapter: int | None = None,
    max_timeline_index: int | None = None,
    visible_to: str | None = None,
    limit: int = 8,
) -> list[Hit]:
    """Filtered ANN search.

    ``visible_to`` enforces per-character knowledge scoping: secret events are
    excluded unless the character participated in or witnessed them.
    """
    where = ["book = %(book)s"]
    params: dict[str, Any] = {"book": book, "q": query_embedding, "limit": limit}
    if kinds:
        where.append("kind = ANY(%(kinds)s)")
        params["kinds"] = kinds
    if max_chapter is not None:
        where.append("(chapter = 0 OR chapter <= %(max_chapter)s)")
        params["max_chapter"] = max_chapter
    if max_timeline_index is not None:
        where.append("(timeline_index = -1 OR timeline_index <= %(max_tl)s)")
        params["max_tl"] = max_timeline_index
    if visible_to is not None:
        where.append("(NOT is_secret OR %(visible_to)s = ANY(characters))")
        params["visible_to"] = visible_to

    sql = f"""
        SELECT kind, content, chapter, timeline_index, characters, is_secret,
               embedding <=> %(q)s::vector AS distance
        FROM chunks
        WHERE {" AND ".join(where)}
        ORDER BY embedding <=> %(q)s::vector
        LIMIT %(limit)s
    """
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [Hit(*row) for row in rows]

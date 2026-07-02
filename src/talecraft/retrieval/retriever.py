"""Scoped retrieval.

Two retrieval surfaces with different trust levels:
- Narrator/Game Master: sees everything up to the player's current position
  (no spoilers from later chapters, but all secrets so far).
- Character (NPC dialogue): additionally excludes secret events the character
  neither participated in nor witnessed, and passages from chapters where the
  character does not appear. NPCs cannot leak what they could not know.
"""

from dataclasses import dataclass

from talecraft.retrieval.embeddings import embed_query
from talecraft.retrieval.store import Hit, search
from talecraft.world.loader import load_world


@dataclass
class ScopedContext:
    hits: list[Hit]

    def render(self) -> str:
        if not self.hits:
            return "(no relevant canon found)"
        lines = []
        for h in self.hits:
            tag = f"{h.kind} ch{h.chapter}" if h.chapter else h.kind
            lines.append(f"[{tag}] {h.content}")
        return "\n\n".join(lines)


def retrieve_for_narrator(
    book: str,
    query: str,
    *,
    max_chapter: int,
    max_timeline_index: int | None = None,
    limit: int = 8,
) -> ScopedContext:
    hits = search(
        book,
        embed_query(query),
        max_chapter=max_chapter,
        max_timeline_index=max_timeline_index,
        limit=limit,
    )
    return ScopedContext(hits=hits)


def retrieve_for_character(
    book: str,
    character: str,
    query: str,
    *,
    max_chapter: int,
    max_timeline_index: int | None = None,
    limit: int = 8,
) -> ScopedContext:
    """Knowledge-scoped retrieval for an NPC.

    Canonicalizes the character name via the world bible, then applies:
    - position gate (no future chapters/events)
    - secrecy gate (no secrets the character wasn't part of)
    - passage gate (only chapters the character appears in, so their 'memory'
      of prose detail matches their presence in the story)
    """
    bible = load_world(book)
    entry = bible.character_by_name(character)
    canonical = entry.canonical_name if entry else character

    q = embed_query(query)
    events = search(
        book,
        q,
        kinds=["event", "character", "location"],
        max_chapter=max_chapter,
        max_timeline_index=max_timeline_index,
        visible_to=canonical,
        limit=limit,
    )
    # Passages: only chapters where this character appears (their lived scenes).
    allowed = set(entry.chapters) if entry else set()
    passages = [
        h
        for h in search(
            book,
            q,
            kinds=["passage"],
            max_chapter=max_chapter,
            visible_to=canonical,
            limit=limit,
        )
        if h.chapter in allowed
    ]
    merged = sorted([*events, *passages], key=lambda h: h.distance)[:limit]
    return ScopedContext(hits=merged)

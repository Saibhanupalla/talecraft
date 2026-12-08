"""Load a compiled world bible from disk."""

import json
from functools import lru_cache

from talecraft.config import DATA_DIR
from talecraft.world.schema import WorldBible


def list_worlds() -> list[dict]:
    """Compiled books available to play, for the library screen."""
    root = DATA_DIR / "world"
    books: list[dict] = []
    if not root.exists():
        return books
    for path in sorted(root.glob("*/world_bible.json")):
        book = path.parent.name.replace("_", "-")
        try:
            bible = load_world(book)
        except Exception:  # pragma: no cover - skip half-compiled worlds
            continue
        parts = list(dict.fromkeys(c.part for c in bible.chapters if c.part))
        blurb = bible.chapters[0].summary if bible.chapters else ""
        books.append(
            {
                "id": book,
                "title": bible.title,
                "chapters": len(bible.chapters),
                "parts": len(parts),
                "beats": len(bible.timeline),
                "cast": len(bible.voice_sheets),
                "blurb": blurb[:220].rsplit(" ", 1)[0] + ("…" if len(blurb) > 220 else ""),
            }
        )
    return books


@lru_cache
def load_world(book: str) -> WorldBible:
    path = DATA_DIR / "world" / book.replace("-", "_") / "world_bible.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No compiled world bible at {path}. Run `talecraft compile --book {book}` first."
        )
    return WorldBible.model_validate(json.loads(path.read_text(encoding="utf-8")))

"""Load a compiled world bible from disk."""

import json
from functools import lru_cache

from talecraft.config import DATA_DIR
from talecraft.world.schema import WorldBible


@lru_cache
def load_world(book: str) -> WorldBible:
    path = DATA_DIR / "world" / book.replace("-", "_") / "world_bible.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No compiled world bible at {path}. Run `talecraft compile --book {book}` first."
        )
    return WorldBible.model_validate(json.loads(path.read_text(encoding="utf-8")))

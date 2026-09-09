"""Deterministic speaker identity for the voice-roster UI."""

from __future__ import annotations

import hashlib
import re
from typing import Any

_SKIP = {"the", "of", "a", "an", "mr", "mrs", "ms", "dr", "sir", "captain", "long"}


def initials_for(name: str) -> str:
    if name.lower() in {"narrator", "narrative"}:
        return "N"
    parts = [p for p in re.split(r"[^\w]+", name) if p]
    words = [p for p in parts if p.lower() not in _SKIP] or parts
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[-1][0]).upper()


def hue_for(name: str) -> int:
    if name.lower() == "narrator":
        return 38
    digest = hashlib.sha256(name.lower().strip().encode()).hexdigest()
    return int(digest[:8], 16) % 360


def speaker_card(name: str, *, kind: str | None = None) -> dict[str, Any]:
    """Stable avatar payload: id, display name, initials, hue."""
    kind = kind or ("narrator" if name == "narrator" else "character")
    display = "Narrator" if name == "narrator" else name
    return {
        "id": name,
        "name": display,
        "initials": initials_for(name),
        "hue": hue_for(name),
        "kind": kind,
    }

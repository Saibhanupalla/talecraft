"""Scene-state-driven ambience cues (Phase 6).

Each chapter of the compiled world bible carries an ``ambience`` field
("storm at sea, creaking timbers"). This module maps that free text onto a
small cue taxonomy the client knows how to render (procedural WebAudio layers
with crossfade). Mapping is deterministic keyword scoring — no LLM in the
audio path, so cues never add latency to a turn.
"""

import re
from dataclasses import dataclass

from talecraft.world.schema import WorldBible

#: cue -> keyword patterns that vote for it. First cue is the fallback.
CUE_KEYWORDS: dict[str, list[str]] = {
    "quiet": [],
    "tavern": ["inn", "tavern", "parlour", "parlor", "fireside", "hearth", "ale", "rum"],
    "coast": ["cove", "coast", "shore", "beach", "tide", "gull", "bay", "surf"],
    "sea": ["sea", "ocean", "voyage", "sail", "wave", "swell", "brine"],
    "ship": ["ship", "deck", "rigging", "timber", "creak", "mast", "anchor", "schooner",
             "hispaniola", "apple barrel", "hold", "cabin"],
    "storm": ["storm", "gale", "thunder", "squall", "tempest", "rain", "wind howl"],
    "night": ["night", "moon", "dark", "midnight", "lantern", "candle"],
    "forest": ["wood", "forest", "thicket", "grove", "leaves", "pine", "marsh edge"],
    "swamp": ["swamp", "marsh", "mire", "fen", "bog", "fever"],
    "battle": ["attack", "battle", "fight", "musket", "cutlass", "pistol", "siege",
               "skirmish", "shot", "stockade under"],
    "camp": ["stockade", "camp", "fire", "blockhouse", "log-house"],
    "cave": ["cave", "cavern", "hollow", "underground"],
}


@dataclass(frozen=True)
class AmbienceCue:
    cue: str
    description: str


def cue_for_text(ambience_text: str) -> str:
    """Score cue keywords against the compiled ambience description."""
    text = ambience_text.lower()
    best, best_score = "quiet", 0
    for cue, keywords in CUE_KEYWORDS.items():
        score = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}", text))
        if score > best_score:
            best, best_score = cue, score
    return best


def cue_for_chapter(bible: WorldBible, chapter: int) -> AmbienceCue:
    for meta in bible.chapters:
        if meta.number == chapter:
            return AmbienceCue(cue=cue_for_text(meta.ambience), description=meta.ambience)
    return AmbienceCue(cue="quiet", description="")

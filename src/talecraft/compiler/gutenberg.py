"""Project Gutenberg ingestion: fetch, cache, strip boilerplate, segment chapters."""

import json
import re
from pathlib import Path

import httpx
from pydantic import BaseModel

from talecraft.config import DATA_DIR

GUTENBERG_DIR = DATA_DIR / "gutenberg"

#: Registry of supported books -> (Gutenberg ebook id, expected chapter count).
BOOKS: dict[str, tuple[int, int]] = {
    "treasure-island": (120, 34),
}

#: Tried in order; the PGLAF mirror serves the same pg<id>.txt files when gutenberg.org is down.
GUTENBERG_MIRRORS = ("https://www.gutenberg.org", "https://gutenberg.pglaf.org")

_START_RE = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*")
_END_RE = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*")

# Part headings like "PART ONE" / "PART TWO", optionally followed by a title line.
_PART_RE = re.compile(r"^PART (ONE|TWO|THREE|FOUR|FIVE|SIX)\b.*$", re.MULTILINE)

# Chapter headings in the body: a roman numeral ALONE on a line, with the chapter
# title on the following line (TOC entries are indented, so they don't match).
# NOTE: numbers are assigned positionally, not from the numeral — the pg120 edition
# misprints chapter XVII's numeral as "XXVII", so numerals are a sanity check only.
_CHAPTER_RE = re.compile(r"^([IVXL]{1,8})\n(.+)$", re.MULTILINE)

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def _roman_to_int(s: str) -> int | None:
    total, prev = 0, 0
    for ch in reversed(s):
        val = _ROMAN.get(ch)
        if val is None:
            return None
        total = total - val if val < prev else total + val
        prev = max(prev, val)
    return total


class Chapter(BaseModel):
    number: int
    title: str
    part: str
    text: str


def fetch_text(book: str) -> str:
    """Download (or load cached) plain text for a registered book."""
    ebook_id, _ = BOOKS[book]
    GUTENBERG_DIR.mkdir(parents=True, exist_ok=True)
    cache = GUTENBERG_DIR / f"{book}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    path = f"cache/epub/{ebook_id}/pg{ebook_id}.txt"
    last_error: httpx.HTTPError | None = None
    for base in GUTENBERG_MIRRORS:
        try:
            resp = httpx.get(f"{base}/{path}", follow_redirects=True, timeout=60)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            last_error = e
            continue
        text = resp.text
        cache.write_text(text, encoding="utf-8")
        return text
    assert last_error is not None
    raise last_error


def strip_boilerplate(raw: str) -> str:
    """Remove the Gutenberg license header/footer and normalize line endings."""
    raw = raw.replace("\r\n", "\n")
    start = _START_RE.search(raw)
    end = _END_RE.search(raw)
    body = raw[start.end() if start else 0 : end.start() if end else len(raw)]
    return body.strip()


def segment_chapters(body: str) -> list[Chapter]:
    """Deterministically split the body into chapters, tracking part membership.

    Body chapter headings are a bare roman numeral line followed by a title line.
    The table of contents is indented, so `^` anchors skip it. Chapter numbers are
    assigned by position (the source contains at least one misprinted numeral).
    """
    parts = list(_PART_RE.finditer(body))
    if not parts:
        raise ValueError("No PART headings found; unexpected edition format")
    prose = body[parts[0].start() :]

    part_spans: list[tuple[int, str]] = [
        (m.start(), m.group(0).strip()) for m in _PART_RE.finditer(prose)
    ]

    candidates: list[tuple[int, str]] = []  # (offset, title)
    for m in _CHAPTER_RE.finditer(prose):
        if _roman_to_int(m.group(1)) is not None:
            candidates.append((m.start(), m.group(2).strip()))

    chapters: list[Chapter] = []
    for i, (off, title) in enumerate(candidates):
        end = candidates[i + 1][0] if i + 1 < len(candidates) else len(prose)
        part = ""
        for p_off, p_title in part_spans:
            if p_off <= off:
                part = p_title
        text = prose[off:end]
        # Drop any trailing PART heading captured at the end of a chapter.
        text = _PART_RE.split(text)[0].strip()
        chapters.append(Chapter(number=i + 1, title=title, part=part, text=text))
    return chapters


def fetch_and_segment(book: str) -> list[Chapter]:
    """Fetch, strip, segment, validate count, and persist chapters as JSON."""
    body = strip_boilerplate(fetch_text(book))
    chapters = segment_chapters(body)
    _, expected = BOOKS[book]
    if len(chapters) != expected:
        raise ValueError(f"Expected {expected} chapters for {book}, got {len(chapters)}")
    out = GUTENBERG_DIR / f"{book}_chapters.json"
    out.write_text(
        json.dumps([c.model_dump() for c in chapters], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return chapters


def load_chapters(book: str) -> list[Chapter]:
    path = GUTENBERG_DIR / f"{book}_chapters.json"
    if not path.exists():
        return fetch_and_segment(book)
    return [Chapter(**c) for c in json.loads(path.read_text(encoding="utf-8"))]


def chapters_path(book: str) -> Path:
    return GUTENBERG_DIR / f"{book}_chapters.json"

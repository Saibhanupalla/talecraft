"""Index a compiled book into the pgvector store."""

from rich.console import Console

from talecraft.compiler.gutenberg import load_chapters
from talecraft.retrieval.embeddings import embed_texts
from talecraft.retrieval.store import Chunk, replace_book
from talecraft.world.loader import load_world

console = Console()

PASSAGE_CHARS = 1400
PASSAGE_OVERLAP = 200
EMBED_BATCH = 64


def chunk_passage_text(text: str) -> list[str]:
    """Split chapter text on paragraph boundaries into ~PASSAGE_CHARS chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if current and len(current) + len(p) > PASSAGE_CHARS:
            chunks.append(current)
            # keep a tail for context overlap
            current = current[-PASSAGE_OVERLAP:] + "\n\n" + p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        chunks.append(current)
    return chunks


def build_chunks(book: str) -> list[Chunk]:
    chapters = load_chapters(book)
    bible = load_world(book)

    chapter_chars: dict[int, list[str]] = {}
    for c in bible.characters:
        for ch in c.chapters:
            chapter_chars.setdefault(ch, []).append(c.canonical_name)

    chunks: list[Chunk] = []
    for ch in chapters:
        for text in chunk_passage_text(ch.text):
            chunks.append(
                Chunk(
                    kind="passage",
                    content=text,
                    chapter=ch.number,
                    characters=chapter_chars.get(ch.number, []),
                )
            )

    for ev in bible.timeline:
        chunks.append(
            Chunk(
                kind="event",
                content=f"[ch{ev.chapter}] {ev.summary}",
                chapter=ev.chapter,
                timeline_index=ev.timeline_index,
                characters=sorted({*ev.participants, *ev.witnesses}),
                is_secret=ev.is_secret,
            )
        )

    for c in bible.characters:
        chunks.append(
            Chunk(
                kind="character",
                content=(
                    f"{c.canonical_name} (aliases: {', '.join(c.aliases) or 'none'}). "
                    f"Role: {c.role}. Traits: {', '.join(c.traits)}. "
                    f"Speech: {c.speech_style}"
                ),
                chapter=c.first_chapter,
                characters=[c.canonical_name],
            )
        )

    for loc in bible.locations:
        chunks.append(
            Chunk(
                kind="location",
                content=f"{loc.canonical_name}: {loc.description}",
                chapter=loc.first_chapter,
            )
        )
    return chunks


def index_book(book: str) -> int:
    chunks = build_chunks(book)
    console.print(f"Embedding {len(chunks)} chunks...")

    def generate():
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i : i + EMBED_BATCH]
            vectors = embed_texts([c.content for c in batch])
            yield from zip(batch, vectors, strict=True)

    n = replace_book(book, generate())
    console.print(f"Indexed {n} chunks into pgvector.")
    return n

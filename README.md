# Talecraft

**A voice-first interactive fiction engine that turns classic books into playable audio adventures.**

Talecraft compiles a public-domain novel into a structured *world bible*, then runs a stateful,
canon-grounded, playable adventure on top of it: a narrator sets scenes, characters speak in
their own voices, and the player acts with free-form natural language — *"sneak below deck"*,
*"ask Silver about the map"*. The engine keeps the story faithful to the book's world while
letting the player bend the plot, and tracks every consequence.

Launch title: **Treasure Island** by Robert Louis Stevenson (Project Gutenberg #120).

> Phase status: the **text-mode engine is complete** (world compiler, scoped retrieval,
> LangGraph game engine, CI-gated eval harness). The **voice loop** (VAD → ASR → engine →
> per-character TTS) and generated soundscapes are the next milestones — see [Roadmap](#roadmap).

## Why this project is interesting

- **Grounded generation with per-character knowledge scoping.** NPCs can only retrieve
  facts they could plausibly know: nothing from future chapters, no secret events they
  neither participated in nor witnessed, and no prose from scenes they weren't in. Long John
  Silver cannot tell you about the apple barrel — because the retrieval layer won't let him see it.
- **A real compiler for fiction.** A five-pass pipeline turns 34 chapters of messy
  19th-century prose into typed, validated world data (characters, aliases, locations,
  an event timeline with secrecy flags, TTS-ready persona sheets).
- **Production LLM patterns end to end.** Prompt caching with a byte-stable prefix,
  structured outputs everywhere, the Batches API for 50%-cost offline compilation,
  model tiering (Opus for narration, Haiku for intent parsing), and a CI gate that fails
  the build when canon consistency regresses.
- **Real-world data is messy.** The Gutenberg edition marks chapters with bare roman
  numerals — and misprints chapter XVII as "XXVII". The ingestion layer survives both.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline compilation (Batches API, 50% cost)"]
    G[Project Gutenberg] --> SEG[Chapter segmentation]
    SEG --> EXT["Per-chapter extraction<br/>(structured outputs)"]
    EXT --> RES[Alias resolution]
    RES --> MERGE[Merge + validation]
    MERGE --> WB[(World bible JSON)]
  end

  subgraph Index["Indexing"]
    WB --> EMB["bge-m3 embeddings"]
    SEG --> EMB
    EMB --> PG[(Postgres + pgvector)]
  end

  subgraph Turn["Per turn (LangGraph)"]
    P[Player input] --> INT["Intent Parser<br/>(Haiku)"]
    INT -->|talk| CAST["Cast: NPC dialogue<br/>(Opus + scoped retrieval)"]
    INT -->|act| GM["Game Master<br/>(Opus + narrator retrieval)"]
    INT -->|meta| META[Repeat / undo / help]
    CAST --> CHR["Chronicler<br/>(rolling memory compression)"]
    GM --> CHR
  end

  PG --> CAST
  PG --> GM
  WB --> GM
```

### The turn loop

1. **Intent Parser** (`claude-haiku-4-5`) types free-form input into a typed intent
   (`move`, `talk`, `examine`, `meta_back`, ...) — the cheap fast path.
2. **Game Master** (`claude-opus-4-7`, adaptive thinking) narrates consequences via a
   structured `GMResponse`: narration plus state deltas (location, inventory, NPC attitudes,
   canon divergences, story-beat advancement). Grounded by narrator-scoped retrieval.
3. **Cast** role-plays one NPC using its compiled persona sheet and *knowledge-scoped*
   retrieval, returning a structured reply + attitude update.
4. **Chronicler** compresses old turns into a rolling summary every few turns so long
   sessions keep a flat token footprint.

### Prompt-cache architecture

The GM and Cast system prompts are frozen strings plus a deterministic world digest /
persona sheet, with a `cache_control` breakpoint on the last stable block (1h TTL).
All volatile state (position, inventory, recent turns) travels in the user message
*after* the breakpoint — so every turn reuses a cached multi-thousand-token prefix at
~10% input cost. Run with `TALECRAFT_DEBUG=1` to see `cache_read_input_tokens` per stage.

### Knowledge scoping (the retrieval design)

Every chunk in pgvector carries metadata: `chapter`, `timeline_index`, `characters[]`,
`is_secret`. Retrieval applies three gates:

| Gate | Narrator | NPC (Cast) |
|---|---|---|
| Position (no future chapters/events) | yes | yes |
| Secrecy (secret events hidden unless present) | — | yes |
| Presence (prose only from chapters the character appears in) | — | yes |

## Repository layout

```
src/talecraft/
  compiler/    # Gutenberg fetch, segmentation, 5-pass world bible compilation
  world/       # world bible schemas (Pydantic, strict) + loader
  retrieval/   # bge-m3 embeddings, pgvector store, scoped retriever
  engine/      # LangGraph graph, GameState, prompts, session persistence, REPL
  llm/         # Anthropic client wrapper: caching, parse(), streaming, batches
  voice/       # (Phase 5) VAD -> ASR -> engine -> TTS loop
  api/         # (Phase 5) FastAPI WebSocket voice sessions
evals/         # golden sets + CI-gated eval harness
tests/         # unit tests (no API calls)
data/          # gutenberg cache (ignored), compiled world bibles (committed)
```

## Setup

Requirements: macOS/Linux, [uv](https://docs.astral.sh/uv/), Postgres 17 + pgvector, an
Anthropic API key.

```sh
brew install uv postgresql@17 pgvector ffmpeg
brew services start postgresql@17
createdb talecraft && psql -d talecraft -c "CREATE EXTENSION vector;"

git clone https://github.com/Saibhanupalla/talecraft && cd talecraft
cp .env.example .env          # add your ANTHROPIC_API_KEY
uv sync
```

## Usage

```sh
uv run talecraft fetch        # download + segment the book (34 chapters)
uv run talecraft compile      # compile the world bible (one-time, Batches API)
uv run talecraft index        # embed + index into pgvector (~2GB model on first run)
uv run talecraft play         # play in text mode
uv run talecraft play --session <id>   # resume a saved session
```

In-game: speak naturally. `"walk down to the bay"`, `"ask Silver about the map"`,
`"say that again"`, `"go back"`. `/state` shows the machine state, `/quit` saves and exits.

## Evals

Four CI-gated tracks (`uv run python -m evals.run_evals`):

| Track | What it measures | Gate |
|---|---|---|
| `retrieval` | hit@5 on 15 plot-point queries against the passage index | ≥ 0.80 |
| `intents` | classification accuracy on 18 labeled free-form commands | ≥ 0.85 |
| `canon` | LLM judge scores NPC replies against knowledge-leak rubrics (e.g. "Silver at ch8 must not know about the apple barrel") | ≥ 0.90 |
| `state` | mechanical invariants over a scripted live session + persistence round-trip | 1.00 |

GitHub Actions runs lint + unit tests on every PR, then the eval suite against a
pgvector service container (small embedding model in CI for speed). A failing gate
fails the build — quality regressions cannot merge. The eval report is uploaded as
a build artifact.

## Cost engineering

- **Batches API** for all offline compilation — 50% off per-token pricing.
- **Prompt caching** — the world digest prefix is written once per session hour, then read
  at ~10% cost every turn.
- **Model tiering** — Haiku handles the per-turn intent fast path and memory compression;
  Opus is reserved for narration, dialogue, and the eval judge.
- All pipeline passes cache intermediates to `data/world/` — re-runs are free.

## Roadmap

- **Phase 5 — voice loop**: browser mic → WebSocket → Silero VAD → faster-whisper
  (distil) → engine → streaming Kokoro TTS with per-character voice presets from the
  compiled `tts_profile` sheets. Latency budget: p95 end-of-speech → first-audio < 2.5s,
  with per-stage instrumentation.
- **Phase 6 — soundscapes + ops**: scene-state-driven ambience cues (each chapter's
  compiled `ambience` field), crossfades, Langfuse tracing across the full turn,
  cost-per-hour-of-play dashboard.
- **More books**: the compiler is book-agnostic — add an entry to `BOOKS` and compile.

## Tech stack

Python 3.12 · [Anthropic Claude API](https://docs.anthropic.com) (Opus 4.7 / Haiku 4.5) ·
LangGraph · Postgres + pgvector · sentence-transformers (bge-m3) · FastAPI · Typer/Rich ·
uv · ruff · pytest · GitHub Actions

## License

MIT — see [LICENSE](LICENSE). *Treasure Island* is in the public domain
(text courtesy of [Project Gutenberg](https://www.gutenberg.org/ebooks/120)).

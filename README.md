# Talecraft

**A voice-first interactive fiction engine that turns classic books into playable audio adventures — local by default, with optional OpenAI for clearer story voice.**

Talecraft compiles a public-domain novel into a structured *world bible*, then runs a stateful,
canon-grounded, playable adventure on top of it: a narrator sets scenes, characters speak in
their own voices, and the player acts with free-form natural language — *"sneak below deck"*,
*"ask Silver about the map"*. The engine keeps the story faithful to the book's world while
letting the player bend the plot, and tracks every consequence.

Most of the stack stays on your machine: embeddings, speech-to-text, voice detection,
and text-to-speech never leave the laptop. Story generation can stay on Ollama, or —
recommended — send only the Game Master and NPC dialogue turns to OpenAI (`gpt-4o-mini`)
so the tale is actually readable while intent parsing and compilation stay local and cheap.

Launch title: **Treasure Island** by Robert Louis Stevenson (Project Gutenberg #120).

> Phase status: **all six phases are built** — world compiler, scoped retrieval, LangGraph
> game engine, CI-gated eval harness, the voice loop (browser mic → VAD → ASR → engine →
> per-character TTS), and scene-driven soundscapes with per-turn latency observability.

## Why this project is interesting

- **Grounded generation with per-character knowledge scoping.** NPCs can only retrieve
  facts they could plausibly know: nothing from future chapters, no secret events they
  neither participated in nor witnessed, and no prose from scenes they weren't in. Long John
  Silver cannot tell you about the apple barrel — because the retrieval layer won't let him see it.
- **A real compiler for fiction.** A five-pass pipeline turns 34 chapters of messy
  19th-century prose into typed, validated world data (characters, aliases, locations,
  an event timeline with secrecy flags, TTS-ready persona sheets).
- **Local-first LLM patterns end to end.** Schema-constrained decoding for structured
  outputs everywhere, a byte-stable prompt prefix that keeps Ollama's KV cache warm across
  turns, model tiering (a 14B model for narration, a 3B model for intent parsing), and a CI
  gate that fails the build when retrieval or intent accuracy regresses.
- **A complete local voice loop.** Browser mic over WebSocket, Silero VAD utterance
  detection, distil-whisper transcription, sentence-streamed Kokoro TTS with deterministic
  per-character voice casting from the compiled `tts_profile` sheets — plus procedural,
  crossfaded ambience driven by each chapter's compiled soundscape. Each new speaker gets
  a roster icon; the active face lights up as voices switch mid-turn.
- **Hybrid inference that keeps the bill small.** A 3B local model classifies intent
  every turn. Compilation stays on Ollama and is cached. Narration and dialogue can use
  OpenAI so the story is actually clear, without paying 14B-quality rates for "look around".
- **Real-world data is messy.** The Gutenberg edition marks chapters with bare roman
  numerals — and misprints chapter XVII as "XXVII". The ingestion layer survives both.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline compilation (local model, cached passes)"]
    G[Project Gutenberg] --> SEG[Chapter segmentation]
    SEG --> EXT["Per-chapter extraction<br/>(schema-constrained outputs)"]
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
    P[Player input] --> INT["Intent Parser<br/>(3B fast model)"]
    INT -->|talk| CAST["Cast: NPC dialogue<br/>(14B + scoped retrieval)"]
    INT -->|act| GM["Game Master<br/>(14B + narrator retrieval)"]
    INT -->|meta| META[Repeat / undo / help]
    CAST --> CHR["Chronicler<br/>(rolling memory compression)"]
    GM --> CHR
  end

  subgraph Voice["Voice loop (Phase 5)"]
    MIC[Browser mic] -->|WebSocket| VAD[Silero VAD]
    VAD --> ASR[faster-whisper]
    ASR --> P
    CHR --> TTS["Kokoro TTS<br/>(per-character voices)"]
    TTS -->|streamed PCM| SPK[Browser playback]
    WB -->|chapter ambience| AMB[Soundscape cues + crossfade]
  end

  PG --> CAST
  PG --> GM
  WB --> GM
```

### The turn loop

1. **Intent Parser** (fast 3B model) types free-form input into a typed intent
   (`move`, `talk`, `examine`, `meta_back`, ...) — the cheap fast path.
2. **Game Master** (14B model) narrates consequences via a structured `GMResponse`:
   narration plus state deltas (location, inventory, NPC attitudes, canon divergences,
   story-beat advancement). Grounded by narrator-scoped retrieval.
3. **Cast** role-plays one NPC using its compiled persona sheet and *knowledge-scoped*
   retrieval, returning a structured reply + attitude update.
4. **Chronicler** compresses old turns into a rolling summary every few turns so long
   sessions keep a flat token footprint.

### Story direction (for players who haven't read the book)

The compiled timeline drives the plot, not the player's knowledge of it. Every Game
Master turn receives a `<story_direction>` block naming the next canonical beat, and
the GM is told to *lead*: people arrive, time passes, the world acts. If a player stalls
for two turns without progress, the director switches to **nudge** mode and brings the
beat to them. Pressing **▶ Continue** (or saying "go on" / "next", or `/next` in the REPL)
performs the next beat immediately and always advances. The situation bar shows
`beat 2/5` for the current chapter, and **💡 Hint** (`/hint`) reveals what is supposed to
happen next.

### The voice loop (Phase 5)

The browser captures mic audio in an AudioWorklet, downsamples to 16 kHz, and streams
raw PCM over the session WebSocket. Server-side, Silero VAD assembles utterances,
distil-whisper transcribes them, the engine runs the turn, and Kokoro renders the reply
**sentence by sentence** — each sentence's audio is shipped as soon as it's synthesized,
so playback starts before the full reply is rendered. Every turn reports
`eos_to_first_audio_ms` (end-of-speech → first audio) against the p95 < 2.5 s budget.

**Voice casting** is deterministic: each compiled `tts_profile` sheet ("gravelly, slow,
West Country") maps to a stable Kokoro voice preset + speaking rate, so Silver always
sounds like Silver across sessions.

**Latency reality check:** structured JSON turns can't stream token-by-token, so
speech→first-audio is dominated by the Game Master generation. On CPU-bound Ollama with
`qwen2.5:14b` that's ~20–30 s per narrated turn; set `MODEL_PRIMARY=qwen2.5:3b` in `.env`
(or run a GPU-backed Ollama) to bring turns down to a few seconds at lower prose quality.
`talecraft stats` shows exactly where your time goes.

### Soundscapes (Phase 6)

Each chapter's compiled `ambience` field ("storm at sea, creaking timbers") maps onto a
small cue taxonomy (`ship`, `storm`, `tavern`, `swamp`, ...) via deterministic keyword
scoring — no LLM in the audio path. The browser renders each cue procedurally with
WebAudio (filtered noise beds, creaks, thunder, fire crackle) and **crossfades** between
cues when the player's position changes chapter.

### Prompt-cache architecture

The GM and Cast system prompts are frozen strings plus a deterministic world digest /
persona sheet — byte-stable across turns. Ollama reuses the KV cache for a stable prompt
prefix, so the multi-thousand-token world digest is only evaluated once per model load;
all volatile state (position, inventory, recent turns) travels in the user message.
Run with `TALECRAFT_DEBUG=1` to see per-stage token counts and latency per turn.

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
  llm/         # local LLM client (Ollama): structured outputs, streaming, batch runs
  voice/       # Silero VAD, faster-whisper ASR, Kokoro TTS + casting, ambience cues
  api/         # FastAPI WebSocket voice sessions
  obs.py       # per-turn spans, turn_metrics table, optional Langfuse export
evals/         # golden sets + CI-gated eval harness
tests/         # unit tests (no model access needed)
web/           # single-file browser client (mic, playback, ambience, transcript)
data/          # gutenberg cache (ignored), compiled world bibles (committed)
models/        # Kokoro TTS weights (auto-downloaded, ignored)
```

## Setup

Requirements: macOS/Linux, [uv](https://docs.astral.sh/uv/), Postgres 17 + pgvector,
[Ollama](https://ollama.com).

```sh
brew install uv postgresql@17 pgvector ollama
brew services start postgresql@17
createdb talecraft && psql -d talecraft -c "CREATE EXTENSION vector;"

ollama pull qwen2.5:14b   # narration / dialogue / compilation
ollama pull qwen2.5:3b    # intent parsing / memory compression

git clone https://github.com/Saibhanupalla/talecraft && cd talecraft
cp .env.example .env
# Optional: paste OPENAI_API_KEY so narration/dialogue use gpt-4o-mini.
# Leave it blank to stay fully local.
uv sync --all-extras
```

## Usage

Treasure Island’s world bible is already in `data/world/treasure_island/`, so `compile`
is only needed when you rebuild from scratch. You still need `fetch` (chapter text for
indexing) and `index` before playing.

```sh
uv run talecraft fetch        # download + segment the book (34 chapters)
uv run talecraft compile      # optional — rebuild the world bible (local model)
uv run talecraft index        # embed + index into pgvector (~2GB model on first run)
uv run talecraft play         # play in text mode
uv run talecraft play --session <id>   # resume a saved session

uv run talecraft voice-setup  # pre-download voice models (Kokoro ~340MB, whisper, VAD)
uv run talecraft voice        # voice server -> open http://127.0.0.1:8765 in a browser
uv run talecraft stats        # per-stage latency/throughput dashboard
```

In-game: speak naturally. `"walk down to the bay"`, `"ask Silver about the map"`,
`"say that again"`, `"go back"`. In text mode, `/state` shows the machine state,
`/quit` saves and exits. In the browser, toggle the mic and just talk — or type.

## Evals

Four gated tracks (`uv run python -m evals.run_evals`); CI runs `retrieval` and `intents`,
while `canon` and `state` run locally:

| Track | What it measures | Gate |
|---|---|---|
| `retrieval` | hit@5 on 15 plot-point queries against the passage index | ≥ 0.80 |
| `intents` | classification accuracy on 18 labeled free-form commands | ≥ 0.85 |
| `canon` | LLM judge scores NPC replies against knowledge-leak rubrics (e.g. "Silver at ch8 must not know about the apple barrel") | ≥ 0.90 |
| `state` | mechanical invariants over a scripted live session + persistence round-trip | 1.00 |

GitHub Actions runs lint + unit tests on every PR, then the eval suite against a
pgvector service container with Ollama and a small model (retrieval + intents tracks;
the heavier canon/state tracks run locally). A failing gate fails the build — quality
regressions cannot merge. The eval report is uploaded as a build artifact.

## Performance engineering

Local models cost time, not dollars — so the observability targets latency:

- **Per-turn spans** — every stage (intent, GM, cast, chronicler, ASR, TTS) is timed and
  its token usage recorded; the voice client shows `speech→audio` per turn.
- **`talecraft stats`** — p95 / average latency and token throughput per stage,
  aggregated from the `turn_metrics` table across sessions.
- **KV-cache-friendly prompts** — byte-stable system prefixes keep Ollama's prompt cache
  warm; volatile state rides in the user message.
- **Model tiering** — the 3B Ollama model handles the per-turn intent fast path and
  memory compression. Narration and dialogue use OpenAI when `OPENAI_API_KEY` is set
  (`gpt-4o-mini` by default), otherwise the local 14B model. Compilation stays local.
- **Sentence-streamed TTS** — audio playback starts after the first sentence is rendered.
- **Langfuse export (optional)** — set `LANGFUSE_*` keys to trace full turns with
  per-stage generations (`uv sync --extra obs`).
- All compilation passes cache intermediates to `data/world/` — re-runs are free.

## Roadmap

- **More books**: the compiler is book-agnostic — add an entry to `BOOKS` and compile.
- **Barge-in**: full-duplex audio with echo cancellation so the player can interrupt
  the narrator mid-sentence.
- **Quantized model auto-selection**: pick model tier by available RAM/VRAM.

## Tech stack

Python 3.12 · [Ollama](https://ollama.com) (qwen2.5 14B / 3B) · LangGraph ·
Postgres + pgvector · sentence-transformers (bge-m3) · Silero VAD · faster-whisper ·
Kokoro TTS (ONNX) · FastAPI WebSockets · Typer/Rich · uv · ruff · pytest · GitHub Actions

## License

MIT — see [LICENSE](LICENSE). *Treasure Island* is in the public domain
(text courtesy of [Project Gutenberg](https://www.gutenberg.org/ebooks/120)).

"""Talecraft command-line interface."""

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True, help="Talecraft: playable audio adventures from books.")
console = Console()


@app.command()
def fetch(book: str = "treasure-island") -> None:
    """Download and segment the source text from Project Gutenberg."""
    from talecraft.compiler.gutenberg import fetch_and_segment

    chapters = fetch_and_segment(book)
    console.print(f"[green]Fetched and segmented {len(chapters)} chapters for '{book}'.[/green]")


@app.command()
def compile(
    book: str = "treasure-island",
    strict: bool = typer.Option(True, help="Fail on unresolved or unvoiced characters."),
) -> None:
    """Compile the world bible via local-LLM extraction passes plus curated fixes."""
    from talecraft.compiler.pipeline import CompileError, compile_world

    try:
        path = compile_world(book, strict=strict)
    except CompileError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"[green]World bible written to {path}[/green]")


@app.command()
def index(book: str = "treasure-island") -> None:
    """Embed and index the book + world bible into pgvector."""
    from talecraft.retrieval.indexer import index_book

    n = index_book(book)
    console.print(f"[green]Indexed {n} chunks.[/green]")


@app.command()
def play(book: str = "treasure-island", session: str | None = None) -> None:
    """Play in text mode (REPL)."""
    from talecraft.engine.repl import run_repl

    run_repl(book, session_id=session)


@app.command()
def voice(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the voice server (browser mic -> VAD -> ASR -> engine -> TTS)."""
    from talecraft.api.server import main

    console.print(f"[green]Voice server on http://{host}:{port} — open it in a browser.[/green]")
    main(host=host, port=port)


@app.command("voice-setup")
def voice_setup() -> None:
    """Pre-download the local voice models (Kokoro TTS, whisper ASR, Silero VAD)."""
    from talecraft.voice import asr, tts

    console.print("Downloading Kokoro TTS model (~340 MB on first run)...")
    tts.ensure_models()
    console.print("Warming up TTS...")
    tts.warm_up()
    console.print("Warming up ASR (downloads whisper weights on first run)...")
    asr.warm_up()
    from talecraft.voice.vad import UtteranceDetector

    UtteranceDetector()
    console.print("[green]Voice models ready.[/green]")


@app.command()
def stats(session: str | None = None) -> None:
    """Latency/throughput dashboard aggregated from per-turn metrics (Phase 6)."""
    from rich.table import Table

    from talecraft.obs import session_stats

    data = session_stats(session)
    scope = f"session {session}" if session else "all sessions"
    console.print(
        f"[bold]{scope}[/bold]: {data['turns']} turns, "
        f"avg {data['avg_turn_ms']:.0f}ms, p95 {data['p95_turn_ms']:.0f}ms per turn"
    )
    labels = {
        "eos_to_first_audio_ms": "end of speech -> first audio",
        "first_line_ms": "input -> first narration line",
    }
    for column, label in labels.items():
        stat = data["latency"][column]
        if stat["n"]:
            console.print(
                f"{label}: p50 {stat['p50_ms']:.0f}ms, p95 {stat['p95_ms']:.0f}ms "
                f"(n={stat['n']})"
            )
        else:
            console.print(f"{label}: no samples yet")
    table = Table(title="Per-stage latency and throughput")
    for col in ("stage", "calls", "avg ms", "p95 ms", "tokens in", "tokens out"):
        table.add_column(col, justify="right" if col != "stage" else "left")
    for s in data["stages"]:
        table.add_row(
            s["stage"], str(s["calls"]), f"{s['avg_ms']:.0f}", f"{s['p95_ms']:.0f}",
            str(s["input_tokens"]), str(s["output_tokens"]),
        )
    console.print(table)


if __name__ == "__main__":
    app()

"""Text-mode play (Phase 3). The voice loop reuses the same engine in Phase 5."""

import os

from rich.console import Console
from rich.panel import Panel

from talecraft.engine.graph import run_turn
from talecraft.engine.prompts import CONTINUE_INPUT, OPENING_INPUT
from talecraft.engine.session import load_session, save_session
from talecraft.engine.state import GameState

console = Console()

__all__ = ["OPENING_INPUT", "run_repl"]


def run_repl(book: str, session_id: str | None = None) -> None:
    debug = bool(os.environ.get("TALECRAFT_DEBUG"))

    game: GameState | None = None
    if session_id:
        game = load_session(session_id)
        if game is None:
            console.print(f"[yellow]No session '{session_id}', starting fresh.[/yellow]")
    if game is None:
        game = GameState(book=book)
        console.print(f"[dim]session: {game.session_id}[/dim]")
        result = run_turn(game, OPENING_INPUT)
        _render(result, debug)
        save_session(game)

    console.print(
        "[dim]Type your action. /next plays the next story beat, /hint shows it, "
        "/quit leaves.[/dim]"
    )
    while True:
        try:
            player = console.input("[bold cyan]> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not player:
            continue
        if player in ("/quit", "/q", "/exit"):
            break
        if player == "/state":
            console.print(game.state_brief())
            continue
        if player == "/hint":
            from talecraft.engine.speech import situation_payload

            hint = situation_payload(game).get("next_beat") or "The story is complete."
            console.print(f"[yellow]Hint: {hint}[/yellow]")
            continue
        if player in ("/next", "/continue"):
            player = CONTINUE_INPUT
        result = run_turn(game, player)
        _render(result, debug)
        save_session(game)

    save_session(game)
    console.print(f"[dim]Saved. Resume with: talecraft play --session {game.session_id}[/dim]")


def _render(result: dict, debug: bool) -> None:
    sit = result.get("situation") or {}
    if sit:
        present = ", ".join(sit.get("present") or []) or "—"
        progress = (
            f" · beat {sit['beat']}/{sit['beats_total']}" if sit.get("beats_total") else ""
        )
        console.print(
            f"[dim]{sit.get('location', '')} · ch{sit.get('chapter', '')} "
            f"{sit.get('chapter_title', '')}{progress} · on stage: {present}[/dim]"
        )
    lines = result.get("lines") or [
        {
            "speaker": result.get("speaker", "narrator"),
            "text": result.get("output_text", ""),
        }
    ]
    for line in lines:
        speaker = line.get("speaker", "narrator")
        title = "Narrator" if speaker == "narrator" else speaker
        style = "cyan" if speaker == "narrator" else "magenta"
        console.print(Panel(line.get("text", ""), title=title, border_style=style))
    if debug and result.get("trace"):
        trace = result["trace"]
        for span in trace["spans"]:
            console.print(
                f"[dim]{span['stage']} ({span['model'] or 'no llm'}): "
                f"in={span['input_tokens']} out={span['output_tokens']} "
                f"{span['duration_ms']:.0f}ms[/dim]"
            )
        console.print(f"[dim]turn total: {trace['total_ms']:.0f}ms[/dim]")

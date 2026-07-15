"""Text-mode play (Phase 3). The voice loop reuses the same engine in Phase 5."""

import os

from rich.console import Console
from rich.panel import Panel

from talecraft.engine.graph import run_turn
from talecraft.engine.session import load_session, save_session
from talecraft.engine.state import GameState

console = Console()

OPENING_INPUT = "(The story begins. Set the opening scene and my situation.)"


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

    console.print("[dim]Type your action, or /quit to leave.[/dim]")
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
        result = run_turn(game, player)
        _render(result, debug)
        save_session(game)

    save_session(game)
    console.print(f"[dim]Saved. Resume with: talecraft play --session {game.session_id}[/dim]")


def _render(result: dict, debug: bool) -> None:
    speaker = result.get("speaker", "narrator")
    text = result.get("output_text", "")
    title = "Narrator" if speaker == "narrator" else speaker
    console.print(Panel(text, title=title, border_style="cyan"))
    if debug and result.get("trace"):
        trace = result["trace"]
        for span in trace["spans"]:
            console.print(
                f"[dim]{span['stage']} ({span['model'] or 'no llm'}): "
                f"in={span['input_tokens']} out={span['output_tokens']} "
                f"{span['duration_ms']:.0f}ms[/dim]"
            )
        console.print(f"[dim]turn total: {trace['total_ms']:.0f}ms[/dim]")

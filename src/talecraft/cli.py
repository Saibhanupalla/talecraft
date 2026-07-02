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
def compile(book: str = "treasure-island", use_batches: bool = True) -> None:
    """Compile the world bible via LLM extraction passes."""
    from talecraft.compiler.pipeline import compile_world

    path = compile_world(book, use_batches=use_batches)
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


if __name__ == "__main__":
    app()

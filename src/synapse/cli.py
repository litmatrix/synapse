"""Command-line interface for Synapse."""

from __future__ import annotations

import typer
from rich.console import Console

from synapse import __version__
from synapse.config import get_settings

console = Console()

app = typer.Typer(
    name="synapse",
    help="Autonomous literature-based discovery agent.",
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def _callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the version and exit.",
        is_eager=True,
    ),
) -> None:
    if version:
        typer.echo(f"synapse {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


@app.command()
def config() -> None:
    """Print the resolved configuration with secrets redacted."""
    settings = get_settings()
    console.print_json(data=settings.model_dump(mode="json"))


def main() -> None:
    """Entry point for the ``synapse`` console script."""
    app()

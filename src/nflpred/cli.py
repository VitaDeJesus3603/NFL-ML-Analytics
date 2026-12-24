"""Command-line interface: `uv run nflpred ...`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nflpred import data
from nflpred.evaluate import MODELS, evaluate, markdown_table

app = typer.Typer(no_args_is_help=True, add_completion=False)

FIRST_SEASON = 2010
LAST_SEASON = 2026

DataDir = Annotated[Path, typer.Option(help="Cache directory for Parquet files.")]


@app.command()
def download(
    season: Annotated[
        list[int] | None, typer.Option(help="Season(s) to download. Default: 2010-2026.")
    ] = None,
    data_dir: DataDir = data.DATA_DIR,
) -> None:
    """Download play-by-play and schedules from nflverse and cache them as Parquet."""
    seasons = season or list(range(FIRST_SEASON, LAST_SEASON + 1))
    try:
        paths = data.download(seasons, data_dir)
    except (RuntimeError, data.MissingColumnsError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for path in paths:
        typer.echo(f"wrote {path}")


@app.command(name="evaluate")
def evaluate_cmd(
    model: Annotated[str, typer.Option(help="Model to evaluate.")] = "baseline",
    season: Annotated[list[int] | None, typer.Option(help="Season(s) to evaluate.")] = None,
    data_dir: DataDir = data.DATA_DIR,
) -> None:
    """Print metrics for a model on one or more seasons."""
    if model not in MODELS:
        typer.echo(f"Error: unknown model {model!r}. Choose from: {', '.join(MODELS)}", err=True)
        raise typer.Exit(1)
    if not season:
        typer.echo("Error: pass at least one --season.", err=True)
        raise typer.Exit(1)
    try:
        schedules = data.load_schedules(data_dir)
        results = {
            s: evaluate(data.load_pbp(s, data_dir), schedules, MODELS[model]) for s in season
        }
    except (data.DataNotCachedError, data.MissingColumnsError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(markdown_table(results))


def main() -> None:
    app()

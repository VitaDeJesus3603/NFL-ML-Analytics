"""Command-line interface: `uv run nflpred ...`."""

from __future__ import annotations

import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from lightgbm.basic import LightGBMError

from nflpred import baseline, data, report
from nflpred import model as model_lib
from nflpred.evaluate import Metrics, eval_frame, evaluate, markdown_table, weighted_metrics
from nflpred.predict import predict, predict_baseline, predict_frame
from nflpred.sources import ReplaySource
from nflpred.sources.replay import format_replay_line, run_replay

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


MODELS = ("baseline", "v1")
REPORT_DIR = Path("reports")


@app.command()
def train(
    data_dir: DataDir = data.DATA_DIR,
    model_dir: Annotated[Path, typer.Option(help="Where to save the model.")] = model_lib.MODEL_DIR,
    trials: Annotated[int, typer.Option(help="Tuning trials on 2024.")] = model_lib.MAX_TRIALS,
) -> None:
    """Tune on 2024, train v1 on 2010-2022, calibrate on 2023, and save it."""
    try:
        fitted = model_lib.train(data_dir, model_dir, trials)
    except (data.DataNotCachedError, data.MissingColumnsError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    val = fitted.meta["validation"]
    typer.echo(f"saved {model_dir}")
    typer.echo(
        f"2024 validation: margin MAE {val['margin_mae']:.2f}, total MAE {val['total_mae']:.2f}, "
        f"team score MAE {val['team_score_mae']:.2f}, Brier {val['brier']:.4f}"
    )


def v1_report(season: int, data_dir: Path, model_dir: Path) -> Metrics:
    fitted = model_lib.V1Model.load(model_dir)

    def both(states: pl.DataFrame) -> pl.DataFrame:
        base = baseline.predict_frame(states)
        return predict_frame(fitted, states).hstack(base.select(pl.all().name.prefix("base_")))

    pbp = data.load_pbp(season, data_dir)
    df = report.report_frame(eval_frame(pbp, data.load_schedules(data_dir), both), pbp)
    importance = {
        name: model_lib.gain_share(fitted.boosters[name]) for name in ("margin", "total", "win")
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "v1.md").write_text(report.render(df, season, fitted.meta, importance))
    (REPORT_DIR / "v1_calibration.svg").write_text(report.calibration_svg(df))
    typer.echo(f"wrote {REPORT_DIR / 'v1.md'}")
    return Metrics(rows=df.height, games=df["game_id"].n_unique(), **weighted_metrics(df))


@app.command(name="evaluate")
def evaluate_cmd(
    model: Annotated[str, typer.Option(help="Model to evaluate: baseline or v1.")] = "baseline",
    season: Annotated[list[int] | None, typer.Option(help="Season(s) to evaluate.")] = None,
    data_dir: DataDir = data.DATA_DIR,
    model_dir: Annotated[Path, typer.Option(help="Saved v1 model.")] = model_lib.MODEL_DIR,
) -> None:
    """Print metrics for a model. For v1 on the test season, also write reports/v1.md."""
    if model not in MODELS:
        typer.echo(f"Error: unknown model {model!r}. Choose from: {', '.join(MODELS)}", err=True)
        raise typer.Exit(1)
    if not season:
        typer.echo("Error: pass at least one --season.", err=True)
        raise typer.Exit(1)
    try:
        schedules = data.load_schedules(data_dir)
        results = {}
        for s in season:
            if model == "v1" and s in model_lib.SPLITS["test"]:
                results[s] = v1_report(s, data_dir, model_dir)
            elif model == "v1":
                fitted = model_lib.V1Model.load(model_dir)
                results[s] = evaluate(
                    data.load_pbp(s, data_dir), schedules, lambda st, m=fitted: predict_frame(m, st)
                )
            else:
                results[s] = evaluate(data.load_pbp(s, data_dir), schedules, baseline.predict_frame)
    except (data.DataNotCachedError, data.MissingColumnsError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(markdown_table(results))


@app.command()
def replay(
    game_id: str,
    speed: Annotated[
        float, typer.Option(help="Game seconds per real second. 0 skips delays.")
    ] = 60,
    quarter: Annotated[int, typer.Option(help="Quarter to start from.")] = 1,
    model: Annotated[str, typer.Option(help="Model to replay: baseline or v1.")] = "v1",
    data_dir: DataDir = data.DATA_DIR,
    model_dir: Annotated[Path, typer.Option(help="Saved v1 model.")] = model_lib.MODEL_DIR,
) -> None:
    """Replay a cached game, printing the pre-play score and prediction."""
    try:
        season, separator, matchup = game_id.partition("_")
        if not separator or not matchup or len(season) != 4 or not season.isdecimal():
            raise ValueError(f"Invalid game ID {game_id!r}; expected an ID like 2025_01_ARI_NO.")
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Choose from: {', '.join(MODELS)}.")
        source = ReplaySource(
            data.load_pbp(int(season), data_dir),
            data.load_schedules(data_dir),
            game_id,
            speed=speed,
            start_quarter=quarter,
        )
        predictor = (
            partial(predict, model=model_lib.V1Model.load(model_dir))
            if model == "v1"
            else predict_baseline
        )
        for update, prediction in run_replay(source, predictor):
            typer.echo(format_replay_line(update, prediction))
    except (FileNotFoundError, ValueError, LightGBMError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command(name="app")
def dashboard(
    data_dir: DataDir = data.DATA_DIR,
    model_dir: Annotated[Path, typer.Option(help="Saved v1 model.")] = model_lib.MODEL_DIR,
    port: Annotated[int, typer.Option(min=1, max=65535, help="Local dashboard port.")] = 8501,
    headless: Annotated[bool, typer.Option(help="Do not open a browser automatically.")] = False,
) -> None:
    """Launch the local Streamlit replay dashboard."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).with_name("app.py")),
            "--server.address=localhost",
            f"--server.port={port}",
            f"--server.headless={str(headless).lower()}",
            "--",
            "--data-dir",
            str(data_dir),
            "--model-dir",
            str(model_dir),
        ],
        check=False,
    )
    if result.returncode:
        raise typer.Exit(result.returncode)


def main() -> None:
    app()

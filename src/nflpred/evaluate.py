"""Metrics, weighted so every game counts equally."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
from pydantic import BaseModel

from nflpred import baseline
from nflpred.state import game_states


class Metrics(BaseModel):
    rows: int
    games: int
    margin_mae: float
    total_mae: float
    team_score_mae: float
    brier: float
    home_wp_brier: float | None = None
    vegas_home_wp_brier: float | None = None


def labels(pbp: pl.DataFrame) -> pl.DataFrame:
    """Final scores per game (including overtime). Labels only, never features."""
    return pbp.group_by("game_id").agg(
        pl.col("home_score").first().cast(pl.Float64).alias("final_home"),
        pl.col("away_score").first().cast(pl.Float64).alias("final_away"),
    )


def _game_weighted_mean(expr: pl.Expr) -> pl.Expr:
    weight = 1.0 / pl.len().over("game_id")
    return (expr * weight).sum() / pl.col("game_id").n_unique()


def weighted_metrics(df: pl.DataFrame) -> dict[str, float]:
    """Compute metrics from columns game_id, pred_margin, pred_total, home_win_p,
    final_home, final_away. Each row is weighted 1 / (rows in its game)."""
    final_margin = pl.col("final_home") - pl.col("final_away")
    final_total = pl.col("final_home") + pl.col("final_away")
    home_win = pl.when(final_margin > 0).then(1.0).when(final_margin < 0).then(0.0).otherwise(0.5)
    pred_home = (pl.col("pred_total") + pl.col("pred_margin")) / 2
    pred_away = (pl.col("pred_total") - pl.col("pred_margin")) / 2
    team_err = (
        (pred_home - pl.col("final_home")).abs() + (pred_away - pl.col("final_away")).abs()
    ) / 2
    exprs = {
        "margin_mae": (pl.col("pred_margin") - final_margin).abs(),
        "total_mae": (pl.col("pred_total") - final_total).abs(),
        "team_score_mae": team_err,
        "brier": (pl.col("home_win_p") - home_win) ** 2,
    }
    for col in ("home_wp", "vegas_home_wp"):
        if col in df.columns:
            exprs[f"{col}_brier"] = (pl.col(col) - home_win) ** 2
    out = df.select(**{k: _game_weighted_mean(v) for k, v in exprs.items()})
    return out.row(0, named=True)


Predictor = Callable[..., baseline.BaselinePrediction]


def evaluate(pbp: pl.DataFrame, schedules: pl.DataFrame, predictor: Predictor) -> Metrics:
    """Evaluate a predictor on every pre-snap state whose play also has nflverse `home_wp`."""
    scored = pbp.filter(pl.col("home_wp").is_not_null())
    states = game_states(scored, schedules)
    preds = [predictor(s) for s in states]
    df = (
        pl.DataFrame(
            {
                "game_id": [s.game_id for s in states],
                "play_id": [s.play_id for s in states],
                "pred_margin": [p.final_margin for p in preds],
                "pred_total": [p.final_total for p in preds],
                "home_win_p": [p.home_win_p for p in preds],
            },
            schema={
                "game_id": pl.String,
                "play_id": pl.Int64,
                "pred_margin": pl.Float64,
                "pred_total": pl.Float64,
                "home_win_p": pl.Float64,
            },
        )
        .join(labels(pbp), on="game_id", how="left")
        .join(
            scored.select("game_id", pl.col("play_id").cast(pl.Int64), "home_wp", "vegas_home_wp"),
            on=["game_id", "play_id"],
            how="left",
        )
    )
    return Metrics(rows=df.height, games=df["game_id"].n_unique(), **weighted_metrics(df))


MODELS: dict[str, Predictor] = {"baseline": baseline.predict}


def markdown_table(results: dict[int, Metrics]) -> str:
    lines = [
        (
            "| Season | Rows | Margin MAE | Total MAE | Team score MAE | Brier "
            "| nflverse `home_wp` Brier | nflverse `vegas_home_wp` Brier |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for season, m in results.items():
        lines.append(
            f"| {season} | {m.rows:,} | {m.margin_mae:.2f} | {m.total_mae:.2f} "
            f"| {m.team_score_mae:.2f} | {m.brier:.4f} | {m.home_wp_brier:.4f} "
            f"| {m.vegas_home_wp_brier:.4f} |"
        )
    return "\n".join(lines)

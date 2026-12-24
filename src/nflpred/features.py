"""GameState -> feature row. Features use GameState fields and nothing else."""

from __future__ import annotations

import polars as pl

from nflpred.state import STATE_FIELDS, GameState

FEATURES: tuple[str, ...] = (
    "home_margin",
    "score_sum",
    "seconds_remaining",
    "spread_remaining",
    "total_line_remaining",
    "home_has_ball",
    "down",
    "ydstogo",
    "yardline_100",
    "home_timeouts",
    "away_timeouts",
    "rest_diff",
)


def feature_frame(states: pl.DataFrame) -> pl.DataFrame:
    """Build features from a frame of GameState rows. Any non-GameState column is dropped first."""
    missing = [c for c in STATE_FIELDS if c not in states.columns]
    if missing:
        raise ValueError(f"not a GameState frame; missing: {', '.join(missing)}")
    f = pl.col("seconds_remaining") / 3600
    return (
        states.select(STATE_FIELDS)
        .select(
            home_margin=pl.col("home_score") - pl.col("away_score"),
            score_sum=pl.col("home_score") + pl.col("away_score"),
            seconds_remaining=pl.col("seconds_remaining"),
            spread_remaining=pl.col("spread_line") * f,
            total_line_remaining=pl.col("total_line") * f,
            home_has_ball=pl.col("posteam") == pl.col("home_team"),
            down=pl.col("down"),
            ydstogo=pl.col("ydstogo"),
            yardline_100=pl.col("yardline_100"),
            home_timeouts=pl.col("home_timeouts"),
            away_timeouts=pl.col("away_timeouts"),
            rest_diff=pl.col("home_rest") - pl.col("away_rest"),
        )
        .cast(pl.Float64)
    )


def states_to_frame(states: list[GameState]) -> pl.DataFrame:
    rows = [s.model_dump() for s in states]
    return pl.DataFrame(rows, schema=None).select(STATE_FIELDS)


def feature_row(state: GameState) -> pl.DataFrame:
    return feature_frame(states_to_frame([state]))

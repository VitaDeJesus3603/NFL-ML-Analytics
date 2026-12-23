"""GameState: the only input the predictor accepts."""

from __future__ import annotations

import polars as pl
from pydantic import BaseModel, ConfigDict

from nflpred.data import PBP_COLUMNS, SCHEDULE_COLUMNS, validate_columns


class GameState(BaseModel):
    """The state of a game just before a snap. Contains nothing from after the snap."""

    model_config = ConfigDict(frozen=True)

    game_id: str
    play_id: int
    season: int
    week: int
    home_team: str
    away_team: str
    quarter: int
    seconds_remaining: float
    home_score: int
    away_score: int
    posteam: str
    down: int
    ydstogo: int
    yardline_100: int
    home_timeouts: int
    away_timeouts: int
    spread_line: float
    total_line: float
    neutral_site: bool
    home_rest: int
    away_rest: int
    postseason: bool

    @property
    def home_margin(self) -> int:
        return self.home_score - self.away_score

    @property
    def score_total(self) -> int:
        return self.home_score + self.away_score


STATE_FIELDS: tuple[str, ...] = tuple(GameState.model_fields)


def state_frame(pbp: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """Turn play-by-play rows into one row per pre-snap state, with GameState columns only.

    Rows are regulation plays (qtr <= 4) with posteam, down, and game_seconds_remaining.
    Scores are pre-play (`posteam_score` / `defteam_score`), never `total_*_score`.
    Timeout counts on a play that charges a timeout (e.g. a lost challenge) are post-play,
    so that timeout is added back.
    Each output row depends only on its own play-by-play row and pregame schedule data.
    """
    validate_columns(pbp, PBP_COLUMNS, "play-by-play")
    validate_columns(schedules, SCHEDULE_COLUMNS, "schedules")
    pregame = schedules.select(SCHEDULE_COLUMNS)
    home_has_ball = pl.col("posteam") == pl.col("home_team")
    charged = pl.col("timeout").fill_null(0) == 1
    home_charged = (charged & (pl.col("timeout_team") == pl.col("home_team"))).fill_null(False)
    away_charged = (charged & (pl.col("timeout_team") == pl.col("away_team"))).fill_null(False)
    return (
        pbp.filter(
            (pl.col("qtr") <= 4)
            & pl.col("posteam").is_not_null()
            & pl.col("down").is_not_null()
            & pl.col("game_seconds_remaining").is_not_null()
        )
        .select(
            "game_id",
            "play_id",
            "season",
            "week",
            "home_team",
            "away_team",
            "posteam",
            "qtr",
            "game_seconds_remaining",
            "down",
            "ydstogo",
            "yardline_100",
            (pl.col("home_timeouts_remaining") + home_charged.cast(pl.Int64)).alias(
                "pre_home_timeouts"
            ),
            (pl.col("away_timeouts_remaining") + away_charged.cast(pl.Int64)).alias(
                "pre_away_timeouts"
            ),
            pl.when(home_has_ball)
            .then(pl.col("posteam_score"))
            .otherwise(pl.col("defteam_score"))
            .alias("pre_home_score"),
            pl.when(home_has_ball)
            .then(pl.col("defteam_score"))
            .otherwise(pl.col("posteam_score"))
            .alias("pre_away_score"),
        )
        .join(pregame, on="game_id", how="left", validate="m:1")
        .select(
            pl.col("game_id"),
            pl.col("play_id").cast(pl.Int64),
            pl.col("season").cast(pl.Int64),
            pl.col("week").cast(pl.Int64),
            pl.col("home_team"),
            pl.col("away_team"),
            pl.col("qtr").cast(pl.Int64).alias("quarter"),
            pl.col("game_seconds_remaining").cast(pl.Float64).alias("seconds_remaining"),
            pl.col("pre_home_score").cast(pl.Int64).alias("home_score"),
            pl.col("pre_away_score").cast(pl.Int64).alias("away_score"),
            pl.col("posteam"),
            pl.col("down").cast(pl.Int64),
            pl.col("ydstogo").cast(pl.Int64),
            pl.col("yardline_100").cast(pl.Int64),
            pl.col("pre_home_timeouts").cast(pl.Int64).alias("home_timeouts"),
            pl.col("pre_away_timeouts").cast(pl.Int64).alias("away_timeouts"),
            pl.col("spread_line").cast(pl.Float64),
            pl.col("total_line").cast(pl.Float64),
            (pl.col("location") == "Neutral").alias("neutral_site"),
            pl.col("home_rest").cast(pl.Int64),
            pl.col("away_rest").cast(pl.Int64),
            (pl.col("game_type") != "REG").alias("postseason"),
        )
    )


def game_states(pbp: pl.DataFrame, schedules: pl.DataFrame) -> list[GameState]:
    """Build validated GameStates from play-by-play rows, in input order."""
    return [GameState(**row) for row in state_frame(pbp, schedules).iter_rows(named=True)]

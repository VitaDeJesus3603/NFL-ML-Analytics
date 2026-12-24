"""Download, cache, and validate nflverse data."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl

DATA_DIR = Path("data")
NETWORK_TIMEOUT_SECONDS = 60

PBP_COLUMNS: tuple[str, ...] = (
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
    "home_timeouts_remaining",
    "away_timeouts_remaining",
    "timeout",
    "timeout_team",
    "posteam_score",
    "defteam_score",
    # Labels and benchmarks: never features.
    "home_score",
    "away_score",
    "result",
    "total",
    "home_wp",
    "vegas_home_wp",
)

SCHEDULE_COLUMNS: tuple[str, ...] = (
    "game_id",
    "game_type",
    "location",
    "spread_line",
    "total_line",
    "home_rest",
    "away_rest",
)


class MissingColumnsError(ValueError):
    """Raised when a data frame lacks columns the pipeline needs."""


class DataNotCachedError(FileNotFoundError):
    """Raised when cached data is requested but has not been downloaded."""


def validate_columns(df: pl.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise MissingColumnsError(
            f"{name} is missing required column(s): {', '.join(missing)}. "
            "nflverse may have renamed or removed them."
        )


def pbp_path(season: int, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"pbp_{season}.parquet"


def schedules_path(data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "schedules.parquet"


def download(seasons: Iterable[int], data_dir: Path = DATA_DIR) -> list[Path]:
    """Download play-by-play for each season plus all schedules, cached as Parquet."""
    import nflreadpy as nfl

    nfl.config.update_config(timeout=NETWORK_TIMEOUT_SECONDS, cache_mode="off")
    data_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        schedules = nfl.load_schedules()
        validate_columns(schedules, SCHEDULE_COLUMNS, "schedules")
        schedules.write_parquet(schedules_path(data_dir))
        written.append(schedules_path(data_dir))
        for season in seasons:
            pbp = nfl.load_pbp([season])
            validate_columns(pbp, PBP_COLUMNS, f"play-by-play {season}")
            pbp.write_parquet(pbp_path(season, data_dir))
            written.append(pbp_path(season, data_dir))
    except MissingColumnsError:
        raise
    except Exception as exc:  # network, HTTP, or parse failures
        raise RuntimeError(f"Download from nflverse failed: {exc}") from exc
    return written


def _read(path: Path, required: Iterable[str], name: str) -> pl.DataFrame:
    if not path.exists():
        raise DataNotCachedError(f"{path} not found. Run `uv run nflpred download` first.")
    df = pl.read_parquet(path)
    validate_columns(df, required, name)
    return df


def load_pbp(season: int, data_dir: Path = DATA_DIR) -> pl.DataFrame:
    return _read(pbp_path(season, data_dir), PBP_COLUMNS, f"play-by-play {season}")


def load_schedules(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    return _read(schedules_path(data_dir), SCHEDULE_COLUMNS, "schedules")

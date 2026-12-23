"""Rebuild the small test fixtures from the cached 2024 data.

Run after `uv run nflpred download --season 2024`:
    uv run python tests/fixtures/build_fixtures.py
"""

from pathlib import Path

import polars as pl

from nflpred import data

# regulation game; overtime game; game with timeouts charged on snaps (lost challenges)
GAMES = ["2024_01_BAL_KC", "2024_17_DEN_CIN", "2024_02_CHI_HOU"]
OUT = Path(__file__).parent

# total_*_score are post-play scores, kept only so tests can prove they are ignored.
COLUMNS = [*data.PBP_COLUMNS, "total_home_score", "total_away_score"]
pbp = data.load_pbp(2024).filter(pl.col("game_id").is_in(GAMES)).select(COLUMNS)
pbp.write_parquet(OUT / "pbp_2024_sample.parquet")
data.load_schedules().filter(pl.col("game_id").is_in(GAMES)).select(
    data.SCHEDULE_COLUMNS
).write_parquet(OUT / "schedules_sample.parquet")

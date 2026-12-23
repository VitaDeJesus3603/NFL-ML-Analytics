from pathlib import Path

import polars as pl
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def pbp() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "pbp_2024_sample.parquet")


@pytest.fixture
def schedules() -> pl.DataFrame:
    return pl.read_parquet(FIXTURES / "schedules_sample.parquet")

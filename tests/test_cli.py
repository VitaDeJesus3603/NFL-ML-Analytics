import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nflpred import data
from nflpred.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


def test_evaluate_baseline(tmp_path):
    shutil.copy(FIXTURES / "pbp_2024_sample.parquet", data.pbp_path(2024, tmp_path))
    shutil.copy(FIXTURES / "schedules_sample.parquet", data.schedules_path(tmp_path))
    result = runner.invoke(
        app, ["evaluate", "--model", "baseline", "--season", "2024", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "| 2024 |" in result.output


def test_evaluate_without_download_fails_clearly(tmp_path):
    result = runner.invoke(app, ["evaluate", "--season", "2024", "--data-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "nflpred download" in result.output


def test_load_validates_columns(tmp_path, pbp):
    pbp.drop("down").write_parquet(data.pbp_path(2024, tmp_path))
    with pytest.raises(data.MissingColumnsError, match="down"):
        data.load_pbp(2024, tmp_path)

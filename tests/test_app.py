import sys
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from nflpred import app, cli, data

REGULATION = "2024_01_BAL_KC"
OVERTIME = "2024_17_DEN_CIN"


@pytest.fixture
def cache(pbp, schedules, tmp_path):
    pbp.write_parquet(data.pbp_path(2024, tmp_path))
    schedules.write_parquet(data.schedules_path(tmp_path))
    return tmp_path


def dashboard(data_dir, model_dir):
    return AppTest.from_function(render_dashboard, args=(str(data_dir), str(model_dir))).run()


def render_dashboard(data_dir, model_dir):
    from pathlib import Path

    from nflpred.app import main

    main(Path(data_dir), Path(model_dir))


def test_empty_cache(tmp_path):
    missing = tmp_path / "missing"
    assert app.discover_games(missing) == []
    page = dashboard(missing, tmp_path)
    assert not page.exception
    assert "uv run nflpred download --season 2025" in page.info[0].value
    assert page.toggle[0].disabled


@pytest.mark.parametrize("problem", ["missing schedules", "missing columns", "corrupt parquet"])
def test_cache_error_is_shown(cache, problem):
    if problem == "missing schedules":
        data.schedules_path(cache).unlink()
    elif problem == "missing columns":
        path = data.pbp_path(2024, cache)
        pl.read_parquet(path).drop("down").write_parquet(path)
    else:
        data.pbp_path(2024, cache).write_bytes(b"not parquet")
    page = dashboard(cache, cache)
    assert not page.exception
    assert len(page.error) == 1
    assert page.error[0].value.startswith("Could not ")
    if problem == "missing columns":
        assert "missing required column(s): down" in page.error[0].value


def test_game_labels(cache):
    assert [(game.game_id, game.label) for game in app.discover_games(cache)] == [
        (REGULATION, "2024 · Week 1 · BAL at KC"),
        ("2024_02_CHI_HOU", "2024 · Week 2 · CHI at HOU"),
        (OVERTIME, "2024 · Week 17 · DEN at CIN"),
    ]


def test_chart_prefix_final_score_and_quarters(cache):
    game = next(game for game in app.discover_games(cache) if game.game_id == OVERTIME)
    steps, result = app.load_replay(game, cache, cache / "missing-model", "baseline")
    q2 = app.jump_to_quarter(steps, 2)
    ot = app.jump_to_quarter(steps, 5)
    assert steps[q2 - 1][0].quarter == 1 and steps[q2][0].quarter == 2
    assert steps[ot - 1][0].quarter == 4 and steps[ot][0].overtime
    assert app.jump_to_quarter(steps, 6) is None
    assert app.chart_data(steps, 0).is_empty()
    assert app.chart_data([], 0).is_empty()
    assert app.final_score([], 0, result) is None
    assert app.final_score(steps, len(steps) - 2, result) is None
    assert app.final_score(steps, len(steps) - 1, result) == (30, 24)

    update, pred = steps[q2]
    steps[q2] = (update, pred.model_copy(update={"margin_low": -2.5, "margin_high": 6.0}))
    history = app.chart_data(steps, q2)
    assert history["Play"].to_list() == [i + 1 for i in range(q2 + 1) if steps[i][1] is not None]
    assert history.row(-1) == (q2 + 1, pred.home_win_p, pred.final_margin, -2.5, 6.0)
    assert history["margin_low"].null_count() == history.height - 1


def test_dashboard_baseline_and_overtime(cache, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py", "--data-dir", str(cache)])
    page = AppTest.from_file(app.__file__).run()
    assert not page.exception
    assert page.selectbox[1].value == "baseline"
    assert not page.success
    page.selectbox[0].select_index(2).run()
    page.session_state.playing = True
    next(button for button in page.button if button.label == "Q1").click().run()
    assert page.session_state.index == 0
    page.session_state.started -= 3
    page.run()
    assert page.session_state.index > 1
    page.session_state.playing = False
    next(button for button in page.button if button.label == "OT").click().run()
    assert not page.exception
    assert page.info[0].value == "Overtime: not modeled"
    assert not page.success
    page.run()
    assert page.info[0].value == "Overtime: not modeled"


def test_model_load_error_can_fall_back(cache):
    (cache / "meta.json").write_text("invalid json")
    page = dashboard(cache, cache)
    assert not page.exception
    assert page.selectbox[1].value == "v1"
    assert page.error[0].value.startswith("Could not load replay:")
    page.selectbox[1].select("baseline").run()
    assert not page.exception
    assert not page.error


@pytest.mark.parametrize("returncode", [0, 2])
def test_app_cli(returncode):
    with patch.object(cli.subprocess, "run", return_value=CompletedProcess([], returncode)) as run:
        result = CliRunner().invoke(
            cli.app,
            [
                "app",
                "--data-dir",
                "cached data",
                "--model-dir",
                "saved model",
                "--port",
                "8901",
                "--headless",
            ],
        )
    assert result.exit_code == returncode, result.output
    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(cli.__file__).with_name("app.py")),
            "--server.address=localhost",
            "--server.port=8901",
            "--server.headless=true",
            "--",
            "--data-dir",
            "cached data",
            "--model-dir",
            "saved model",
        ],
        check=False,
    )

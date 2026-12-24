from functools import partial
from itertools import pairwise

import polars as pl
import pytest
from typer.testing import CliRunner

from nflpred import baseline, data, model
from nflpred.cli import app
from nflpred.evaluate import labels
from nflpred.predict import Prediction, predict, predict_baseline, predict_frame
from nflpred.sources import ReplaySource
from nflpred.sources.replay import format_clock, format_replay_line, run_replay
from nflpred.state import STATE_FIELDS, GameState, state_frame

REGULATION = "2024_01_BAL_KC"
OVERTIME = "2024_17_DEN_CIN"


def test_replay_matches_v1_batch(pbp, schedules):
    states = state_frame(pbp, schedules)
    targets = model.add_targets(states, labels(pbp))
    train = targets.filter(pl.col("game_id") != REGULATION)
    cal = targets.filter(pl.col("game_id") == REGULATION)
    small = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_boost_round": 10,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "feature_fraction": 1.0,
        "lambda_l2": 0.0,
    }
    fitted = model.fit_v1(train, cal, dict.fromkeys(("margin", "total", "win"), small))
    game_states = states.filter(pl.col("game_id") == REGULATION).sort("play_id")
    batch = predict_frame(fitted, game_states).rename(
        {
            "pred_home": "home_score",
            "pred_away": "away_score",
            "pred_margin": "final_margin",
            "pred_total": "final_total",
        }
    )
    replayed = [
        (update.play_id, prediction.model_dump())
        for update, prediction in run_replay(
            ReplaySource(pbp, schedules, REGULATION), partial(predict, model=fitted)
        )
        if update.state is not None
    ]
    assert replayed == list(zip(game_states["play_id"], batch.iter_rows(named=True), strict=True))


def test_replay_matches_baseline_batch(pbp, schedules):
    states = state_frame(pbp, schedules).filter(pl.col("game_id") == OVERTIME).sort("play_id")
    batch = baseline.predict_frame(states)
    replayed = [
        (update.play_id, prediction.home_score, prediction.away_score, prediction.home_win_p)
        for update, prediction in run_replay(
            ReplaySource(pbp, schedules, OVERTIME), predict_baseline
        )
        if update.state is not None
    ]
    expected = [
        (
            state["play_id"],
            max(state["home_score"], (total + margin) / 2),
            max(state["away_score"], (total - margin) / 2),
            probability,
        )
        for state, (margin, total, probability) in zip(
            states.iter_rows(named=True), batch.iter_rows(), strict=True
        )
    ]
    assert replayed == expected


def test_predictor_only_sees_pre_play_state(pbp, schedules):
    states = state_frame(pbp, schedules).filter(pl.col("game_id") == REGULATION).sort("play_id")
    game = pbp.filter(pl.col("game_id") == REGULATION).sort("play_id")
    cutoff = game["play_id"][game.height // 2]
    final_columns = ("home_score", "away_score", "result", "total")
    scrambled = game.with_columns(
        pl.col(*final_columns, "total_home_score", "total_away_score") + 100,
        pl.when(pl.col("play_id") > cutoff)
        .then(pl.col("posteam_score") + 30)
        .otherwise(pl.col("posteam_score"))
        .alias("posteam_score"),
    )
    scrambled_schedule = schedules.with_columns(*(pl.lit(99).alias(name) for name in final_columns))
    seen = []

    def predictor(state: GameState) -> Prediction:
        assert type(state) is GameState
        assert tuple(vars(state)) == STATE_FIELDS
        seen.append(state.model_dump())
        return predict_baseline(state)

    before = list(run_replay(ReplaySource(pbp, schedules, REGULATION), predictor))
    assert seen == states.to_dicts()
    seen.clear()
    after = list(run_replay(ReplaySource(scrambled, scrambled_schedule, REGULATION), predictor))
    assert len(seen) == states.height
    no_ranges = {"margin_low", "margin_high", "total_low", "total_high"}
    for (old, old_pred), (new, new_pred) in zip(before, after, strict=True):
        if old.play_id <= cutoff:
            assert old == new
            if old_pred is None:
                assert new_pred is None
            else:
                assert old_pred.model_dump(exclude=no_ranges) == new_pred.model_dump(
                    exclude=no_ranges
                )
    assert before[-1][0] != after[-1][0]


@pytest.mark.parametrize(("game_id", "last_quarter"), [(REGULATION, 4), (OVERTIME, 5)])
def test_full_game_and_prediction_carry(pbp, schedules, game_id, last_quarter):
    rows = pbp.filter(pl.col("game_id") == game_id).sort("play_id")
    seen = []

    def predictor(state: GameState) -> Prediction:
        assert state.quarter <= 4
        seen.append(state.play_id)
        return predict_baseline(state)

    replay = list(run_replay(ReplaySource(pbp.reverse(), schedules, game_id), predictor))
    assert [update.play_id for update, _ in replay] == rows["play_id"].to_list()
    assert [update.play_id for update, _ in replay if update.state is not None] == seen
    opening, opening_prediction = replay[0]
    assert opening.quarter == 1
    assert opening.home_score == opening.away_score == 0
    assert opening.state is opening_prediction is None
    assert format_replay_line(opening, opening_prediction).endswith("| -")
    assert replay[-1][0].quarter == last_quarter
    last_prediction = None
    for update, prediction in replay:
        if update.quarter > 4:
            assert update.overtime
            assert update.state is prediction is None
            assert format_replay_line(update, prediction).endswith("Overtime: not modeled")
        elif update.state is None:
            assert not update.overtime
            assert prediction is last_prediction
        else:
            assert prediction is not None
            last_prediction = prediction


@pytest.mark.parametrize(
    ("play_id", "expected_final"), [(3134, "BAL 16 - KC 26"), (3354, "BAL 21 - KC 26")]
)
def test_carried_prediction_display_respects_current_scores(
    pbp, schedules, play_id, expected_final
):
    source = ReplaySource(pbp, schedules, REGULATION)
    update, prediction = next(
        (update, prediction)
        for update, prediction in run_replay(source, predict_baseline)
        if update.play_id == play_id
    )
    assert update.state is None
    assert prediction is not None
    pred_home, pred_away = prediction.display_scores
    assert pred_home < update.home_score or pred_away < update.away_score
    assert f" | Final: {expected_final} | " in format_replay_line(update, prediction)


def test_speed_and_quarter_jump(pbp, schedules):
    sleeps = []
    game = pbp.filter(pl.col("game_id") == REGULATION).sort("play_id")
    q2_start = game.filter(pl.col("qtr") == 2)["play_id"].first()
    game = game.with_columns(
        pl.when(pl.col("play_id") != q2_start).then(pl.col(column)).alias(column)
        for column in ("down", "posteam", "posteam_score", "defteam_score")
    )
    source = ReplaySource(
        game, schedules, REGULATION, speed=60, start_quarter=2, sleep=sleeps.append
    )
    jumped = list(source)
    seconds = game.filter(pl.col("qtr") >= 2)["game_seconds_remaining"].to_list()
    assert sleeps == [
        (a - b) / 60 for a, b in pairwise(seconds) if a is not None and b is not None and a > b
    ]
    assert jumped[0].quarter == 2
    assert jumped[0].play_id == q2_start
    assert jumped[0].state is None
    assert (jumped[0].home_score, jumped[0].away_score) == (7, 7)
    assert format_clock(2, jumped[0].seconds_remaining) == "Q2 15:00"
    assert format_clock(1, None) == "Q1 --:--"
    assert format_clock(5, 600) == "OT 10:00"
    source.jump_to_quarter(4)
    assert all(update.quarter == 4 for update in source)
    source.jump_to_quarter(5)
    assert not list(run_replay(source, predict_baseline))
    with pytest.raises(ValueError, match="at least 1"):
        source.jump_to_quarter(0)
    sleeps.clear()
    list(ReplaySource(game, schedules, REGULATION, speed=0, sleep=sleeps.append))
    assert not sleeps


def test_missing_game_in_schedules(pbp, schedules):
    with pytest.raises(ValueError, match="not found in schedules"):
        ReplaySource(pbp, schedules.clear(), REGULATION)


def test_cli_replay(pbp, schedules, tmp_path):
    runner = CliRunner()
    args = ["--speed", "0", "--data-dir", str(tmp_path), "--model-dir", str(tmp_path)]
    missing_data = runner.invoke(app, ["replay", REGULATION, *args])
    assert missing_data.exit_code == 1
    assert "nflpred download" in missing_data.stderr

    pbp.write_parquet(data.pbp_path(2024, tmp_path))
    schedules.write_parquet(data.schedules_path(tmp_path))
    missing_model = runner.invoke(app, ["replay", REGULATION, *args])
    assert missing_model.exit_code == 1
    assert "nflpred train" in missing_model.stderr

    args += ["--model", "baseline"]
    missing_game = runner.invoke(app, ["replay", "2024_01_A_B", *args])
    assert missing_game.exit_code == 1
    assert "not found in play-by-play" in missing_game.stderr
    invalid_game = runner.invoke(app, ["replay", "invalid", *args])
    assert invalid_game.exit_code == 1
    assert "Invalid game ID" in invalid_game.stderr

    result = runner.invoke(app, ["replay", OVERTIME, "--quarter", "4", *args])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].startswith("Q4 ")
    assert any(
        "Final:" in line and "Winner:" in line and "Win probability:" in line for line in lines
    )
    assert lines[-1].endswith("Overtime: not modeled")

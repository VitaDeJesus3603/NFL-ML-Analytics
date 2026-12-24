import math

import polars as pl
import pytest

from nflpred import model
from nflpred.evaluate import labels
from nflpred.features import FEATURES, feature_frame
from nflpred.predict import TOSS_UP, apply_output_rules, predict, predict_frame
from nflpred.state import game_states, state_frame

LEAKING = {
    "home_score",
    "away_score",
    "result",
    "total",
    "total_home_score",
    "total_away_score",
    "epa",
    "wpa",
    "desc",
    "series_result",
    "fixed_drive_result",
    "wp",
    "home_wp",
    "vegas_home_wp",
    "ep",
}
SMALL = {
    "objective": "regression",
    "learning_rate": 0.1,
    "num_boost_round": 20,
    "num_leaves": 7,
    "min_data_in_leaf": 5,
    "feature_fraction": 1.0,
    "lambda_l2": 0.0,
}


def test_feature_list_has_no_leaking_column():
    names = set(FEATURES)
    assert not names & LEAKING
    assert not [n for n in names if n.endswith("_post")]


def test_features_ignore_labels_and_leaking_columns(pbp, schedules):
    scrambled = pbp.with_columns(
        home_score=pl.col("home_score") + 17,
        away_score=pl.col("away_score") * 3,
        result=-pl.col("result"),
        total=pl.col("total") + 40,
        total_home_score=pl.col("total_home_score") + 9,
        total_away_score=pl.col("total_away_score") + 9,
        epa=pl.lit(5.0),
        wpa=pl.lit(0.5),
        wp=pl.lit(0.5),
        home_wp=pl.lit(0.5),
        vegas_home_wp=pl.lit(0.5),
        ep=pl.lit(1.0),
    )
    before = feature_frame(state_frame(pbp, schedules))
    after = feature_frame(state_frame(scrambled, schedules))
    assert before.equals(after)
    assert before.columns == list(FEATURES)


def test_season_splits_do_not_overlap():
    seasons = [s for split in model.SPLITS.values() for s in split]
    assert len(seasons) == len(set(seasons))
    assert model.SPLITS["train"] == tuple(range(2010, 2023))
    assert model.SPLITS["calibrate"] == (2023,)
    assert model.SPLITS["validate"] == (2024,)
    assert model.SPLITS["test"] == (2025,)
    assert max(model.SPLITS["train"]) < min(model.SPLITS["calibrate"])


def frames(pbp, schedules):
    df = model.add_targets(state_frame(pbp, schedules), labels(pbp))
    games = sorted(df["game_id"].unique())
    return df.filter(pl.col("game_id") != games[0]), df.filter(pl.col("game_id") == games[0])


def test_weights_count_each_game_equally(pbp, schedules):
    train, _ = frames(pbp, schedules)
    per_game = train.group_by("game_id").agg(pl.col("weight").sum())["weight"]
    assert per_game.to_list() == pytest.approx([1.0] * len(per_game))
    rows = train.group_by("game_id").agg(pl.len(), pl.col("weight").first())
    assert (rows["weight"] * rows["len"]).to_list() == pytest.approx([1.0] * rows.height)


def test_training_twice_gives_same_metrics(pbp, schedules, tmp_path):
    train, calib = frames(pbp, schedules)
    configs = {"margin": SMALL, "total": SMALL, "win": SMALL}
    first = model.fit_v1(train, calib, configs)
    second = model.fit_v1(train, calib, configs)
    assert model.validation_metrics(first, train) == model.validation_metrics(second, train)
    first.save(tmp_path)
    loaded = model.V1Model.load(tmp_path)
    assert loaded.raw_predict(train).equals(first.raw_predict(train))


def test_tuning_is_capped_at_30_trials(pbp, schedules):
    train, calib = frames(pbp, schedules)
    with pytest.raises(ValueError):
        model.tune(train, calib, train, trials=31)


def test_predicted_scores_never_below_current_score(pbp, schedules):
    train, calib = frames(pbp, schedules)
    fitted = model.fit_v1(train, calib, {"margin": SMALL, "total": SMALL, "win": SMALL})
    states = state_frame(pbp, schedules)
    out = predict_frame(fitted, states)
    assert (out["pred_home"] >= states["home_score"]).all()
    assert (out["pred_away"] >= states["away_score"]).all()
    for state in game_states(pbp, schedules)[::50]:
        pred = predict(state, fitted)
        assert pred.home_score >= state.home_score
        assert pred.away_score >= state.away_score


def test_output_rules_floor_and_winner(pbp, schedules):
    states = state_frame(pbp, schedules).head(3)
    raw = pl.DataFrame(
        {
            "rem_margin": [-30.0, 0.0, 10.0],
            "rem_total": [-50.0, 0.0, 10.0],
            "home_win_p": [0.9, 0.5, 0.2],
            "margin_q10": [-5.0, -5.0, -5.0],
            "margin_q90": [5.0, 5.0, 5.0],
            "total_q10": [-3.0, 0.0, 0.0],
            "total_q90": [9.0, 9.0, 9.0],
        }
    )
    out = apply_output_rules(states, raw)
    assert (out["pred_home"] >= states["home_score"]).all()
    assert (out["pred_away"] >= states["away_score"]).all()
    assert (out["total_low"] >= states["home_score"] + states["away_score"]).all()
    assert out["winner"].to_list() == [states["home_team"][0], TOSS_UP, states["away_team"][2]]
    home, away = out["pred_home"][2], out["pred_away"][2]
    assert out["score_disagrees"][2] == (math.floor(away + 0.5) <= math.floor(home + 0.5))

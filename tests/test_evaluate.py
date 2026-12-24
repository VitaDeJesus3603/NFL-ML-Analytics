import polars as pl
import pytest

from nflpred.baseline import predict_frame
from nflpred.evaluate import evaluate, weighted_metrics


def test_games_weighted_equally():
    df = pl.DataFrame(
        {
            "game_id": ["a", "b", "b", "b"],
            "pred_margin": [0.0, 1.0, 1.0, 4.0],
            "pred_total": [40.0, 40.0, 40.0, 40.0],
            "home_win_p": [0.5, 1.0, 1.0, 1.0],
            "final_home": [24.0, 20.0, 20.0, 20.0],
            "final_away": [20.0, 20.0, 20.0, 20.0],
        }
    )
    m = weighted_metrics(df)
    # Game a: margin err 4. Game b (tie): errors 1, 1, 4 -> mean 2. Equal weight -> 3.
    assert m["margin_mae"] == pytest.approx(3.0)
    assert m["total_mae"] == pytest.approx((4.0 + 0.0) / 2)
    # Game a: home 20 vs 24, away 20 vs 20 -> 2. Game b: rows 0.5, 0.5, 2 -> 1. Mean 1.5.
    assert m["team_score_mae"] == pytest.approx(1.5)
    # Game a: (0.5-1)^2; game b is a tie (0.5): (1-0.5)^2.
    assert m["brier"] == pytest.approx(0.25)


def test_evaluate_fixture(pbp, schedules):
    m = evaluate(pbp, schedules, predict_frame)
    assert m.games == 3
    assert (
        m.rows
        == pbp.filter(
            (pl.col("qtr") <= 4)
            & pl.col("posteam").is_not_null()
            & pl.col("down").is_not_null()
            & pl.col("home_wp").is_not_null()
        ).height
    )
    assert 0 < m.brier < 0.5
    assert m.home_wp_brier is not None

import math
from statistics import NormalDist

import pytest

from nflpred.baseline import MARGIN_SD, predict
from nflpred.state import GameState


def make_state(**overrides) -> GameState:
    fields = {
        "game_id": "g",
        "play_id": 1,
        "season": 2024,
        "week": 1,
        "home_team": "KC",
        "away_team": "BAL",
        "quarter": 1,
        "seconds_remaining": 3600.0,
        "home_score": 0,
        "away_score": 0,
        "posteam": "BAL",
        "down": 1,
        "ydstogo": 10,
        "yardline_100": 70,
        "home_timeouts": 3,
        "away_timeouts": 3,
        "spread_line": 3.0,
        "total_line": 46.0,
        "neutral_site": False,
        "home_rest": 7,
        "away_rest": 7,
        "postseason": False,
    }
    return GameState(**(fields | overrides))


def test_kickoff_equals_pregame_lines():
    p = predict(make_state())
    assert p.final_margin == pytest.approx(3.0)
    assert p.final_total == pytest.approx(46.0)
    assert p.home_win_p == pytest.approx(NormalDist().cdf(3.0 / MARGIN_SD))


def test_halftime_formula():
    p = predict(make_state(seconds_remaining=1800.0, home_score=10, away_score=14))
    assert p.final_margin == pytest.approx(-4 + 3.0 * 0.5)
    assert p.final_total == pytest.approx(24 + 46.0 * 0.5)
    assert p.home_win_p == pytest.approx(NormalDist().cdf(-2.5 / (MARGIN_SD * math.sqrt(0.5))))


def test_zero_seconds_uses_floor():
    p = predict(make_state(seconds_remaining=0.0, home_score=21, away_score=20))
    assert p.final_margin == pytest.approx(1.0)
    assert p.home_win_p == pytest.approx(NormalDist().cdf(1.0 / (MARGIN_SD / 60)))

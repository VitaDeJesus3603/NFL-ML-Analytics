"""Clock-decay baseline from SPEC section 5."""

from __future__ import annotations

import math
from statistics import NormalDist

import polars as pl
from pydantic import BaseModel

from nflpred.state import GameState

MARGIN_SD = 13.12
_NORMAL = NormalDist()


class BaselinePrediction(BaseModel):
    final_margin: float
    final_total: float
    home_win_p: float


def predict(state: GameState) -> BaselinePrediction:
    f = state.seconds_remaining / 3600
    final_margin = state.home_margin + state.spread_line * f
    final_total = state.score_total + state.total_line * f
    home_win_p = _NORMAL.cdf(final_margin / (MARGIN_SD * math.sqrt(max(f, 1 / 3600))))
    return BaselinePrediction(
        final_margin=final_margin, final_total=final_total, home_win_p=home_win_p
    )


def predict_frame(states: pl.DataFrame) -> pl.DataFrame:
    """Apply `predict` to every GameState row of a frame."""
    preds = [predict(GameState(**row)) for row in states.iter_rows(named=True)]
    return pl.DataFrame(
        {
            "pred_margin": [p.final_margin for p in preds],
            "pred_total": [p.final_total for p in preds],
            "home_win_p": [p.home_win_p for p in preds],
        },
        schema={"pred_margin": pl.Float64, "pred_total": pl.Float64, "home_win_p": pl.Float64},
    )

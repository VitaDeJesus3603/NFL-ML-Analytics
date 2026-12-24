"""Clock-decay baseline from SPEC section 5."""

from __future__ import annotations

import math
from statistics import NormalDist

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

"""predict(GameState) -> Prediction, with the output rules in SPEC section 4."""

from __future__ import annotations

import logging
import math
from functools import cache

import polars as pl
from pydantic import BaseModel

from nflpred import baseline
from nflpred.features import states_to_frame
from nflpred.model import MODEL_DIR, V1Model
from nflpred.state import GameState

log = logging.getLogger(__name__)

TOSS_UP_LOW = 0.45
TOSS_UP_HIGH = 0.55
TOSS_UP = "Toss-up"


class Prediction(BaseModel):
    home_score: float
    away_score: float
    final_margin: float
    final_total: float
    margin_low: float
    margin_high: float
    total_low: float
    total_high: float
    home_win_p: float
    winner: str
    score_disagrees: bool

    @property
    def display_scores(self) -> tuple[int, int]:
        return display_round(self.home_score), display_round(self.away_score)


def display_round(x: float) -> int:
    return math.floor(x + 0.5)


def apply_output_rules(states: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    """Turn raw remaining-points predictions into final scores, ranges, and a winner."""
    s = states.select("home_team", "away_team", "home_score", "away_score").with_columns(
        raw.select(pl.all().cast(pl.Float64))
    )
    cur_margin = pl.col("home_score") - pl.col("away_score")
    cur_total = pl.col("home_score") + pl.col("away_score")
    total = cur_total + pl.col("rem_total")
    margin = cur_margin + pl.col("rem_margin")
    p = pl.col("home_win_p")
    disp_home = (pl.col("pred_home") + 0.5).floor()
    disp_away = (pl.col("pred_away") + 0.5).floor()
    return (
        s.with_columns(
            pred_home=pl.max_horizontal((total + margin) / 2, pl.col("home_score")),
            pred_away=pl.max_horizontal((total - margin) / 2, pl.col("away_score")),
        )
        .with_columns(
            pred_margin=pl.col("pred_home") - pl.col("pred_away"),
            pred_total=pl.col("pred_home") + pl.col("pred_away"),
            margin_low=cur_margin + pl.min_horizontal("margin_q10", "margin_q90"),
            margin_high=cur_margin + pl.max_horizontal("margin_q10", "margin_q90"),
            total_low=cur_total + pl.min_horizontal("total_q10", "total_q90").clip(lower_bound=0),
            total_high=cur_total + pl.max_horizontal("total_q10", "total_q90").clip(lower_bound=0),
            winner=pl.when(p > TOSS_UP_HIGH)
            .then(pl.col("home_team"))
            .when(p < TOSS_UP_LOW)
            .then(pl.col("away_team"))
            .otherwise(pl.lit(TOSS_UP)),
            score_disagrees=((p > TOSS_UP_HIGH) & (disp_home <= disp_away))
            | ((p < TOSS_UP_LOW) & (disp_away <= disp_home)),
        )
        .select(
            "pred_home",
            "pred_away",
            "pred_margin",
            "pred_total",
            "margin_low",
            "margin_high",
            "total_low",
            "total_high",
            "home_win_p",
            "winner",
            "score_disagrees",
        )
    )


def predict_frame(model: V1Model, states: pl.DataFrame) -> pl.DataFrame:
    return apply_output_rules(states, model.raw_predict(states))


@cache
def load_model() -> V1Model:
    return V1Model.load(MODEL_DIR)


def predict(state: GameState, model: V1Model | None = None) -> Prediction:
    """Predict the final result from one GameState. Overtime is not modeled."""
    if state.quarter > 4:
        raise ValueError("Overtime: not modeled")
    row = predict_frame(model or load_model(), states_to_frame([state])).row(0, named=True)
    return _prediction_from_row(state, row)


def predict_baseline(state: GameState) -> Prediction:
    """Apply the common display rules to the clock-decay baseline from one state."""
    if state.quarter > 4:
        raise ValueError("Overtime: not modeled")
    states = states_to_frame([state])
    raw = baseline.predict_frame(states).select(
        rem_margin=pl.col("pred_margin") - state.home_margin,
        rem_total=pl.col("pred_total") - state.score_total,
        home_win_p=pl.col("home_win_p"),
        margin_q10=pl.lit(math.nan),
        margin_q90=pl.lit(math.nan),
        total_q10=pl.lit(math.nan),
        total_q90=pl.lit(math.nan),
    )
    return _prediction_from_row(state, apply_output_rules(states, raw).row(0, named=True))


def _prediction_from_row(state: GameState, row: dict) -> Prediction:
    pred = Prediction(
        home_score=row["pred_home"],
        away_score=row["pred_away"],
        final_margin=row["pred_margin"],
        final_total=row["pred_total"],
        **{k: row[k] for k in Prediction.model_fields if k in row},
    )
    if pred.score_disagrees:
        log.warning(
            "%s play %s: win probability %.3f picks %s but predicted score is %s-%s",
            state.game_id,
            state.play_id,
            pred.home_win_p,
            pred.winner,
            *pred.display_scores,
        )
    return pred

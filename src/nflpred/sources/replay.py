"""Replay the recorded pre-play timeline of a game."""

import time
from collections.abc import Callable, Iterator

import polars as pl

from nflpred.predict import Prediction
from nflpred.sources.base import GameSource, GameUpdate
from nflpred.state import GameState, state_frame


class ReplaySource:
    def __init__(
        self,
        pbp: pl.DataFrame,
        schedules: pl.DataFrame,
        game_id: str,
        speed: float = 0.0,
        start_quarter: int = 1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.jump_to_quarter(start_quarter)
        self._speed = speed
        self._sleep = sleep
        game = pbp.filter(pl.col("game_id") == game_id).sort("play_id")
        if game.is_empty():
            raise ValueError(f"Game {game_id!r} not found in play-by-play data.")
        schedule = schedules.filter(pl.col("game_id") == game_id)
        if schedule.is_empty():
            raise ValueError(f"Game {game_id!r} not found in schedules.")
        self._states = {
            row["play_id"]: row for row in state_frame(game, schedule).iter_rows(named=True)
        }
        self._timeline = game.select(
            "game_id",
            "play_id",
            "home_team",
            "away_team",
            "qtr",
            "game_seconds_remaining",
            "posteam",
            "posteam_score",
            "defteam_score",
        )

    def jump_to_quarter(self, quarter: int) -> None:
        """Start the next iteration at the requested quarter or overtime period."""
        if quarter < 1:
            raise ValueError("Quarter must be at least 1.")
        self._start_quarter = quarter

    def __iter__(self) -> Iterator[GameUpdate]:
        start_quarter = self._start_quarter
        home_score = away_score = 0
        quarter = 1
        previous_seconds = None
        previous_clock = None
        for row in self._timeline.iter_rows(named=True):
            if row["qtr"] is not None:
                quarter = int(row["qtr"])
            posteam = row["posteam"]
            offense, defense = row["posteam_score"], row["defteam_score"]
            if offense is not None and defense is not None:
                if posteam == row["home_team"]:
                    home_score, away_score = offense, defense
                elif posteam == row["away_team"]:
                    home_score, away_score = defense, offense
            if quarter < start_quarter:
                continue
            seconds = row["game_seconds_remaining"]
            overtime = quarter > 4
            clock = quarter if overtime else 0
            if (
                self._speed > 0
                and clock == previous_clock
                and previous_seconds is not None
                and seconds is not None
            ):
                delay = max(0.0, previous_seconds - seconds) / self._speed
                if delay:
                    self._sleep(delay)
            previous_seconds, previous_clock = seconds, clock
            state = self._states.get(row["play_id"])
            yield GameUpdate(
                game_id=row["game_id"],
                play_id=row["play_id"],
                quarter=quarter,
                seconds_remaining=seconds,
                home_team=row["home_team"],
                away_team=row["away_team"],
                home_score=home_score,
                away_score=away_score,
                state=GameState(**state) if state is not None else None,
                overtime=overtime,
            )


def run_replay(
    source: GameSource, predictor: Callable[[GameState], Prediction]
) -> Iterator[tuple[GameUpdate, Prediction | None]]:
    last_prediction = None
    for update in source:
        if update.overtime:
            yield update, None
            continue
        if update.state is not None:
            last_prediction = predictor(update.state)
        yield update, last_prediction


def format_clock(quarter: int, seconds_remaining: float | None) -> str:
    period = "OT" if quarter > 4 else f"Q{quarter}"
    if seconds_remaining is None:
        return f"{period} --:--"
    offset = (4 - quarter) * 900 if quarter <= 4 else 0
    minutes, seconds = divmod(max(0, int(seconds_remaining) - offset), 60)
    return f"{period} {minutes}:{seconds:02d}"


def format_replay_line(update: GameUpdate, prediction: Prediction | None) -> str:
    clock = format_clock(update.quarter, update.seconds_remaining)
    away, home = update.away_team, update.home_team
    score = f"{away} {update.away_score} - {home} {update.home_score}"
    if update.overtime:
        return f"{clock} | {score} | Overtime: not modeled"
    if prediction is None:
        return f"{clock} | {score} | -"
    pred_home, pred_away = prediction.display_scores
    pred_home = max(pred_home, update.home_score)
    pred_away = max(pred_away, update.away_score)
    return (
        f"{clock} | {score} | Final: {away} {pred_away} - {home} {pred_home}"
        f" | Winner: {prediction.winner} | Win probability: {home} {prediction.home_win_p:.1%}"
    )

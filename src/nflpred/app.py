"""Local Streamlit dashboard for replaying cached NFL games."""

import argparse
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import polars as pl
import streamlit as st
from lightgbm.basic import LightGBMError

from nflpred import data
from nflpred.model import MODEL_DIR, V1Model
from nflpred.predict import Prediction, predict, predict_baseline
from nflpred.sources import ReplaySource
from nflpred.sources.base import GameUpdate
from nflpred.sources.replay import format_clock, run_replay

Step = tuple[GameUpdate, Prediction | None]
SPEEDS = (1, 5, 30, 60, 300)
DOWNLOAD = "uv run nflpred download --season 2025"
LOAD_ERRORS = (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError, LightGBMError)


@dataclass(frozen=True)
class Game:
    game_id: str
    season: int
    week: int
    away: str
    home: str

    @property
    def label(self) -> str:
        return f"{self.season} · Week {self.week} · {self.away} at {self.home}"


def discover_games(data_dir: Path) -> list[Game]:
    """List cached games with matching schedules, using only matchup metadata."""
    paths = [
        path
        for path in data_dir.glob("pbp_*.parquet")
        if path.stem.removeprefix("pbp_").isdecimal()
    ]
    if not paths:
        return []
    schedules = data.load_schedules(data_dir)
    games = []
    for path in sorted(paths):
        catalog = (
            pl.scan_parquet(path)
            .select("game_id", "season", "week", "away_team", "home_team")
            .unique()
            .collect()
            .join(schedules.select("game_id").unique(), on="game_id", how="semi")
        )
        games.extend(Game(*row) for row in catalog.iter_rows())
    return sorted(games, key=lambda g: (-g.season, g.week, g.game_id))


def load_replay(
    game: Game, data_dir: Path, model_dir: Path, model: str
) -> tuple[list[Step], tuple[int, int] | None]:
    """Build the timeline and keep the final result separate from predictor input."""
    pbp = data.load_pbp(game.season, data_dir).filter(pl.col("game_id") == game.game_id)
    source = ReplaySource(pbp, data.load_schedules(data_dir), game.game_id)
    predictor = (
        partial(predict, model=V1Model.load(model_dir)) if model == "v1" else predict_baseline
    )
    steps = list(run_replay(source, predictor))
    home, away = pbp.select("home_score", "away_score").row(0)
    return steps, (int(home), int(away)) if home is not None and away is not None else None


def chart_data(steps: Sequence[Step], current_index: int) -> pl.DataFrame:
    """Chart observations through the current replay step, with no look-ahead."""
    return pl.DataFrame(
        [
            (i, pred.home_win_p, pred.final_margin, pred.margin_low, pred.margin_high)
            for i, (_, pred) in enumerate(steps[: max(0, current_index + 1)], start=1)
            if pred is not None
        ],
        schema={
            "Play": pl.Int64,
            "home_win_p": pl.Float64,
            "final_margin": pl.Float64,
            "margin_low": pl.Float64,
            "margin_high": pl.Float64,
        },
        orient="row",
    ).with_columns(pl.col("margin_low", "margin_high").fill_nan(None))


def final_score(
    steps: Sequence[Step], current_index: int, result: tuple[int, int] | None
) -> tuple[int, int] | None:
    return result if steps and current_index >= len(steps) - 1 else None


def jump_to_quarter(steps: Sequence[Step], quarter: int) -> int | None:
    return next((i for i, (update, _) in enumerate(steps) if update.quarter == quarter), None)


def _score(update: GameUpdate, home: int, away: int) -> str:
    return f"{update.away_team} {away} – {update.home_team} {home}"


def _range(low: float, high: float) -> str:
    return f"{low:.1f} to {high:.1f} pts" if math.isfinite(low) and math.isfinite(high) else "—"


def _show_state(update: GameUpdate, pred: Prediction | None) -> None:
    current, prediction = st.columns(2)
    with current:
        st.subheader("Current state")
        st.metric(
            format_clock(update.quarter, update.seconds_remaining),
            _score(update, update.home_score, update.away_score),
        )
        if (state := update.state) is not None:
            st.write(
                f"Possession: **{state.posteam}** · Down: **{state.down}** · "
                f"Distance: **{state.ydstogo} yd** · **{state.yardline_100} yd** to end zone"
            )
        else:
            st.caption("Possession and down information unavailable for this update.")
    with prediction:
        st.subheader("Prediction")
        if update.overtime:
            st.info("Overtime: not modeled")
        elif pred is None:
            st.caption("Waiting for the first modeled snap.")
        else:
            home, away = pred.display_scores
            st.metric(
                "Predicted final score",
                _score(update, max(home, update.home_score), max(away, update.away_score)),
            )
            st.write(
                f"Winner: **{pred.winner}** · {update.home_team} win probability: "
                f"**{pred.home_win_p:.1%}**"
            )
            st.caption(
                f"80% margin: {_range(pred.margin_low, pred.margin_high)} · "
                f"80% total: {_range(pred.total_low, pred.total_high)}"
            )


def _show_charts(steps: Sequence[Step], index: int) -> None:
    history = chart_data(steps, index)
    probability, margin = st.columns(2)
    with probability:
        st.subheader("Home Win Probability")
        st.line_chart(history.rename({"home_win_p": "Probability"}), x="Play", y="Probability")
    with margin:
        st.subheader("Predicted Margin")
        bounds = ["margin_low", "margin_high"] if history["margin_low"].count() else []
        st.line_chart(history, x="Play", y=["final_margin", *bounds])
        st.caption("Home minus away (points). Bounds show the 80% range when available.")


def _delay(previous: GameUpdate, upcoming: GameUpdate, speed: int) -> float:
    before, after = previous.seconds_remaining, upcoming.seconds_remaining
    if (
        before is None
        or after is None
        or (upcoming.overtime and previous.quarter != upcoming.quarter)
    ):
        return 0.0
    return max(0.0, before - after) / speed


def _show_replay(steps: list[Step], result: tuple[int, int] | None) -> None:
    state = st.session_state
    last_index = len(steps) - 1
    play, pause, speed_box = st.columns([1, 1, 3])
    speed = speed_box.selectbox("Speed", SPEEDS, index=3, format_func=lambda value: f"{value}×")
    if play.button("Play", disabled=state.playing):
        if state.index == last_index:
            state.index = 0
        state.playing = True
        state.started = time.monotonic()
        st.rerun()
    if pause.button("Pause", disabled=not state.playing):
        state.playing = False
        st.rerun()

    st.caption("Jump to quarter")
    quarters = [1, 2, 3, 4]
    if any(update.overtime for update, _ in steps):
        quarters.append(5)
    jumped = False
    for quarter, column in zip(quarters, st.columns(len(quarters)), strict=True):
        target = jump_to_quarter(steps, quarter)
        if column.button("OT" if quarter == 5 else f"Q{quarter}", disabled=target is None):
            state.index = target
            state.started = time.monotonic()
            jumped = True

    if state.playing and not jumped:
        now = time.monotonic()
        while state.index < last_index:
            delay = _delay(steps[state.index][0], steps[state.index + 1][0], speed)
            if now - state.started < delay:
                break
            state.index += 1
            state.started += delay
    if state.playing and state.index == last_index:
        state.playing = False
        st.rerun()

    st.caption(f"Play {state.index + 1} of {len(steps)}")
    update, pred = steps[state.index]
    _show_state(update, pred)
    if (score := final_score(steps, state.index, result)) is not None:
        st.success(f"Final score: {_score(update, *score)}")
    _show_charts(steps, state.index)


def main(data_dir: Path = data.DATA_DIR, model_dir: Path = MODEL_DIR) -> None:
    st.set_page_config(page_title="NFL Live Score Predictor", layout="wide")
    st.title("NFL Live Score Predictor")
    st.toggle("Live mode (coming soon)", disabled=True)
    try:
        with st.spinner("Looking for cached games…"):
            games = discover_games(data_dir)
    except LOAD_ERRORS as exc:
        st.error(f"Could not read the game cache: {exc}")
        return
    if not games:
        st.info(f"No cached games in `{data_dir}`. Run `{DOWNLOAD}` to get started.")
        return

    picker, model_picker = st.columns([3, 1])
    game = picker.selectbox("Game", games, format_func=lambda item: item.label)
    available = (model_dir / "meta.json").is_file()
    model = model_picker.selectbox("Model", ("v1", "baseline") if available else ("baseline",))
    if not available:
        model_picker.caption("Train v1 to enable it.")

    state = st.session_state
    selection = (game.game_id, data_dir, model_dir, model)
    if state.get("selection") != selection:
        try:
            with st.spinner("Loading game and predictions…"):
                state.replay = load_replay(game, data_dir, model_dir, model)
        except LOAD_ERRORS as exc:
            st.error(f"Could not load replay: {exc}")
            return
        state.selection = selection
        state.index = 0
        state.playing = False
    steps, result = state.replay
    if not steps:
        st.info("This game has no replay steps.")
        return
    st.fragment(run_every=0.15 if state.playing else None)(_show_replay)(steps, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=data.DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    main(args.data_dir, args.model_dir)

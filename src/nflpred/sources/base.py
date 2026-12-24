"""Shared interface for replay and live game updates."""

from collections.abc import Iterator
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from nflpred.state import GameState


class GameUpdate(BaseModel):
    """A pre-play update, with a model-ready state only for regulation snaps."""

    model_config = ConfigDict(frozen=True)

    game_id: str
    play_id: int
    quarter: int
    seconds_remaining: float | None
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    state: GameState | None
    overtime: bool


class GameSource(Protocol):
    def __iter__(self) -> Iterator[GameUpdate]: ...

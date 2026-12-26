"""Interfaces between the steps of the study and the outside world."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import numpy as np
import pandas as pd

# A trained score model: it gets the inputs of some matches and returns their predicted totals.
Predictor = Callable[[pd.DataFrame], np.ndarray]


class BallRecord(NamedTuple):
    """One ball. The columns are explained in `domain/innings.py`."""

    over: int
    ball: int
    batter: str
    bowler: str
    runs: int
    extras: int
    legal: bool
    wicket: bool


@dataclass(frozen=True)
class MatchRecord:
    """One match, with the names as they are in the source.

    `balls` has the first innings only. `target` and `target_overs` are what the second team
    got. They are None if there was no second innings.
    """

    match: str
    league: str
    season_name: str
    date: date
    venue: str
    batting_team: str
    bowling_team: str
    has_result: bool
    rain_rule: bool
    target: int | None
    target_overs: float | None
    balls: tuple[BallRecord, ...]


class MatchSource(Protocol):
    """A place where matches come from."""

    def read(self) -> Iterable[MatchRecord]:
        """Return all matches."""


class TableStore(Protocol):
    """A place where tables are kept."""

    def save(self, name: str, table: pd.DataFrame) -> None:
        """Save a table under a name."""

    def load(self, name: str) -> pd.DataFrame:
        """Load a saved table."""


class ScoreModel(Protocol):
    """A way to learn the final total from the state after 10 overs."""

    name: str

    def train(self, inputs: pd.DataFrame, totals: pd.Series) -> Predictor:
        """Learn from these matches only."""


class Tracker(Protocol):
    """A record of all runs, to answer later: which settings gave which numbers?"""

    def log_run(
        self,
        experiment: str,
        name: str,
        settings: Mapping[str, object],
        numbers: Mapping[str, float],
        files: Sequence[Path] = (),
        by_season: Mapping[int, Mapping[str, float]] | None = None,
    ) -> None:
        """Save one finished run. An experiment is a group of runs that can be compared.

        `by_season` has the same numbers for every season, so that they can be drawn as a line.
        """


class RunLog(Protocol):
    """A place where every agent run is kept, with all its checks and its answer."""

    def add(self, record: Mapping[str, Any]) -> None:
        """Save one run at once, so that a crash loses nothing."""

    def read(self) -> list[dict[str, Any]]:
        """All saved runs, the oldest first."""


class ChatError(Exception):
    """The LLM could not be reached, or it did not reply."""


@dataclass(frozen=True)
class FunctionSpec:
    """A function that the LLM may call. `parameters` is a JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class FunctionCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class FunctionResult:
    call_id: str
    name: str
    content: str


@dataclass(frozen=True)
class Reply:
    """What the LLM sent back: function calls, text, or both."""

    calls: tuple[FunctionCall, ...] = ()
    text: str = ""


@dataclass(frozen=True)
class RunStats:
    """What a session cost. `seconds` is the time spent waiting for the LLM."""

    replies: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: RunStats) -> RunStats:
        return RunStats(
            replies=self.replies + other.replies,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            seconds=self.seconds + other.seconds,
        )


class ChatModel(Protocol):
    """An LLM. One session handles one case, so one case never influences the next."""

    name: str

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        """Open a new, empty session."""

    def send(self, message: str) -> Reply:
        """Send a message and wait for the reply."""

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        """Send the results of function calls and wait for the reply."""

    def close(self) -> RunStats:
        """End the session. This must also work after an error."""

"""The answers that the study allows: causes, faulty parts, actions and bugs."""

from __future__ import annotations

from enum import StrEnum


class Cause(StrEnum):
    """Why the prediction error rose. "Not sure" means that no problem was found."""

    GAME_CHANGED = "game_changed"
    DATA_BROKE = "data_broke"
    BOTH = "both"
    NOT_SURE = "not_sure"


class DataState(StrEnum):
    """The first question: is the data right?"""

    RIGHT = "right"
    WRONG = "wrong"


class GameState(StrEnum):
    """The second question: where do teams end now, after the same first 10 overs?

    With names like "higher_totals", an LLM compares only the totals, and forgets the first overs.
    """

    SAME = "same"
    ENDS_HIGHER = "ends_higher"
    ENDS_LOWER = "ends_lower"


class Verdict(StrEnum):
    """What a number shows: teams play differently now, or something was recorded wrongly.

    "Possible or impossible?" sounds simpler, but then an LLM finds an excuse for every number.
    """

    REAL_CRICKET = "real_cricket"
    BROKEN_RULE = "broken_rule"


def find_cause(data: DataState, game: GameState) -> Cause:
    """The two answers together are the cause."""
    data_broke = data is DataState.WRONG
    if game is GameState.SAME:
        return Cause.DATA_BROKE if data_broke else Cause.NOT_SURE
    return Cause.BOTH if data_broke else Cause.GAME_CHANGED


class FaultyPart(StrEnum):
    """Which part of the data is wrong.

    No bug breaks the venues or the teams. They are here so that the choices do not give hints.
    The names are clear on purpose. With only "balls", an LLM thinks of everything about the balls.
    """

    BALLS = "number_of_balls"
    RUNS = "runs"
    WICKETS = "wickets"
    VENUES = "venues"
    TEAMS = "teams"
    NONE = "none"

    @classmethod
    def _missing_(cls, value: object) -> FaultyPart | None:
        """The logs of Day 6 have the old name."""
        return cls.BALLS if value == "balls" else None


class Action(StrEnum):
    """What to do about the problem."""

    RETRAIN = "retrain"
    REPAIR = "repair"
    REPAIR_THEN_RETRAIN = "repair_then_retrain"
    DO_NOTHING = "do_nothing"
    ASK_HUMAN = "ask_human"


class Bug(StrEnum):
    """The four data bugs that we add to clean data. See `bugs.py`."""

    MISSING_BALLS = "missing_balls"
    REPEATED_BALLS = "repeated_balls"
    LOST_RUNS = "lost_runs"
    REPEATED_WICKETS = "repeated_wickets"

    @property
    def faulty_part(self) -> FaultyPart:
        return _FAULTY_PARTS[self]


_FAULTY_PARTS = {
    Bug.MISSING_BALLS: FaultyPart.BALLS,
    Bug.REPEATED_BALLS: FaultyPart.BALLS,
    Bug.LOST_RUNS: FaultyPart.RUNS,
    Bug.REPEATED_WICKETS: FaultyPart.WICKETS,
}

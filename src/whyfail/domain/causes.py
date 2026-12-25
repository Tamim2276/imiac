"""The answers that the study allows: causes, faulty parts, actions and bugs."""

from enum import StrEnum


class Cause(StrEnum):
    """Why the prediction error rose."""

    GAME_CHANGED = "game_changed"
    DATA_BROKE = "data_broke"
    BOTH = "both"
    NOT_SURE = "not_sure"


class FaultyPart(StrEnum):
    """Which part of the data is wrong.

    No bug breaks the venues or the teams. They are here so that the choices do not give hints.
    """

    BALLS = "balls"
    RUNS = "runs"
    WICKETS = "wickets"
    VENUES = "venues"
    TEAMS = "teams"
    NONE = "none"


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

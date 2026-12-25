"""The answers that the study allows: causes, faulty parts, actions and bugs."""

from enum import StrEnum


class Cause(StrEnum):
    """Why the prediction error rose."""

    GAME_CHANGED = "game_changed"
    DATA_BROKE = "data_broke"
    BOTH = "both"
    NOT_SURE = "not_sure"


class FaultyPart(StrEnum):
    """Which part of the data is wrong."""

    BALLS = "balls"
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
    """The four data bugs that we add to clean data."""

    MISSING_BALLS = "missing_balls"
    REPEATED_BALLS = "repeated_balls"
    MIXED_VENUES = "mixed_venues"
    MIXED_TEAMS = "mixed_teams"

    @property
    def faulty_part(self) -> FaultyPart:
        return _FAULTY_PARTS[self]


_FAULTY_PARTS = {
    Bug.MISSING_BALLS: FaultyPart.BALLS,
    Bug.REPEATED_BALLS: FaultyPart.BALLS,
    Bug.MIXED_VENUES: FaultyPart.VENUES,
    Bug.MIXED_TEAMS: FaultyPart.TEAMS,
}

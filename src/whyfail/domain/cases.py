"""A test case, and the truth about it."""

from dataclasses import dataclass

import pandas as pd

from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.measures import Measure

_RIGHT_ACTIONS = {
    Cause.GAME_CHANGED: Action.RETRAIN,
    Cause.DATA_BROKE: Action.REPAIR,
    Cause.BOTH: Action.REPAIR_THEN_RETRAIN,
}


@dataclass(frozen=True, eq=False)
class Case:
    """Everything that an agent may see: two tables without names or dates."""

    case_id: str
    innings: pd.DataFrame
    balls: pd.DataFrame


@dataclass(frozen=True)
class Truth:
    """What really happened in a case. Agents must never see this.

    `clues` are the measures that show the cause. An agent needs all of them.
    """

    case_id: str
    cause: Cause
    faulty_part: FaultyPart
    season: str
    clues: tuple[Measure, ...]

    def __post_init__(self) -> None:
        if self.cause not in _RIGHT_ACTIONS:
            raise ValueError(f"{self.cause} cannot be a true cause")
        data_is_clean = self.cause is Cause.GAME_CHANGED
        if data_is_clean != (self.faulty_part is FaultyPart.NONE):
            raise ValueError(f"cause {self.cause} does not fit faulty part {self.faulty_part}")

    @property
    def right_action(self) -> Action:
        return _RIGHT_ACTIONS[self.cause]

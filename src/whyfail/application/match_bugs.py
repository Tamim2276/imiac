"""Give a bug the right size, so that its alert looks like the alert of a real change.

An alert has two numbers: the average error of the score model, and the direction of the error.
From the outside, both causes then look the same. Only the data can show what happened.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from whyfail.application.ports import Predictor
from whyfail.application.score_errors import find_errors
from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug
from whyfail.domain.features import STATE
from whyfail.domain.innings import Matches, state_after_10


class CannotCopyError(Exception):
    """No size of the bug comes close enough to the real change."""


@dataclass(frozen=True)
class Alert:
    """What the monitoring of the score model shows for some matches."""

    average_error: float
    direction: float


@dataclass(frozen=True)
class BugSettings:
    """`largest_size` is a limit for each bug. `closest` is the largest allowed gap in runs."""

    size_step: float
    largest_size: Mapping[Bug, float]
    closest: float


@dataclass(frozen=True, eq=False)
class BrokenMatches:
    size: float
    matches: Matches
    alert: Alert


def measure_alert(matches: Matches, predict: Predictor) -> Alert:
    """Predict the totals from these balls, and compare them with the real totals."""
    state = state_after_10(matches.balls)[STATE]
    errors = find_errors(matches.innings.drop(columns=STATE).join(state, on="match"), predict)
    return Alert(average_error=float(errors.abs().mean()), direction=float(errors.mean()))


def copy_direction(
    matches: Matches,
    predict: Predictor,
    bug: Bug,
    direction: float,
    settings: BugSettings,
    seed: int,
) -> BrokenMatches:
    """Try many sizes of the bug, and keep the one with the closest direction."""
    largest = settings.largest_size[bug]
    tries = []
    for size in np.linspace(0, largest, round(largest / settings.size_step) + 1):
        broken = Matches(matches.innings, add_bug(matches.balls, bug, size, seed))
        tries.append(BrokenMatches(float(size), broken, measure_alert(broken, predict)))
    best = min(tries, key=lambda one: abs(one.alert.direction - direction))
    if abs(best.alert.direction - direction) > settings.closest:
        raise CannotCopyError(
            f"{bug} cannot copy a direction of {direction:.1f} runs."
            f" The closest is {best.alert.direction:.1f}"
        )
    return best

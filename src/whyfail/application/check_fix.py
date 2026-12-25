"""Does a fix really work? We try it on the real data, so the right answer is not our opinion.

A fix works if all of this is true:
    1. The data is the same as the clean records again.
    2. On clean matches, the model is not clearly too low or too high any more.
    3. After a retraining, the average error on clean matches is smaller than before.

"Retrain" means that a new, simple model learns from the matches with the alert. Every match is
predicted by a model that learned from all the others, so no model is tested on a match it knows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from whyfail.application.half_seasons import interval_of_direction
from whyfail.application.match_bugs import Alert, innings_from_balls
from whyfail.application.ports import Predictor, ScoreModel
from whyfail.application.score_errors import find_errors, learn
from whyfail.domain.causes import Action
from whyfail.domain.features import STATE
from whyfail.domain.innings import Matches

FIXES = (Action.RETRAIN, Action.REPAIR, Action.REPAIR_THEN_RETRAIN)
_REPAIRS = (Action.REPAIR, Action.REPAIR_THEN_RETRAIN)
_RETRAININGS = (Action.RETRAIN, Action.REPAIR_THEN_RETRAIN)


@dataclass(frozen=True)
class FixResult:
    """`alert` is measured on clean matches, after the fix."""

    alert: Alert
    data_is_clean: bool
    works: bool


def check_fix(
    action: Action,
    received: Matches,
    clean: Matches,
    old_model: Predictor,
    new_model: ScoreModel,
    seed: int,
) -> FixResult:
    """`received` is the data with the alert. A repair loads the clean records again."""
    data = clean if action in _REPAIRS else received
    data_is_clean = data.balls.equals(clean.balls)
    before = find_errors(innings_from_balls(clean), old_model)
    after = _errors_after_retraining(data, clean, new_model) if action in _RETRAININGS else before
    retraining_helps = action not in _RETRAININGS or after.abs().mean() < before.abs().mean()
    return FixResult(
        Alert(average_error=float(after.abs().mean()), direction=float(after.mean())),
        data_is_clean,
        works=bool(data_is_clean and retraining_helps and _is_right(after, seed)),
    )


def _is_right(errors: pd.Series, seed: int) -> bool:
    low, high = interval_of_direction(errors, seed)
    return low <= 0 <= high


def _errors_after_retraining(data: Matches, clean: Matches, model: ScoreModel) -> pd.Series:
    """Learn from the data as it is, but predict the clean matches."""
    lessons, tests = innings_from_balls(data), innings_from_balls(clean)
    errors = []
    for number in range(len(tests)):
        others = np.arange(len(lessons)) != number
        predict = learn(lessons[others], model, STATE)
        errors.append(find_errors(tests.iloc[[number]], predict, STATE))
    return pd.concat(errors)

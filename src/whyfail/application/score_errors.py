"""Train a score model on some matches and measure its errors on others.

An error is the predicted total minus the real total. So minus means "predicted too low".
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from whyfail.application.ports import Predictor, ScoreModel
from whyfail.domain.features import FEATURES, TARGET


def learn(matches: pd.DataFrame, model: ScoreModel, inputs: Sequence[str] = FEATURES) -> Predictor:
    return model.train(matches[list(inputs)], matches[TARGET])


def find_errors(
    matches: pd.DataFrame, predict: Predictor, inputs: Sequence[str] = FEATURES
) -> pd.Series:
    """One error for every match."""
    return pd.Series(predict(matches[list(inputs)]), index=matches.index) - matches[TARGET]

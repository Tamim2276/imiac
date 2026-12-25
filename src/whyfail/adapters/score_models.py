"""Three ways to predict the final total. All follow the interface `ScoreModel`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

from whyfail.application.ports import Predictor


class LightGBMModel:
    """Many small decision trees. Each tree corrects the errors of the trees before it."""

    name = "LightGBM"

    def __init__(self, seed: int, **settings: float) -> None:
        self._settings = {"random_state": seed, **settings}

    def train(self, inputs: pd.DataFrame, totals: pd.Series) -> Predictor:
        # One thread is fast enough for this small data, and the result is always the same.
        fixed = {"n_jobs": 1, "deterministic": True, "force_row_wise": True, "verbose": -1}
        return LGBMRegressor(**self._settings, **fixed).fit(inputs, totals).predict


class LinearModel:
    """One weight for every input. This is the second opinion."""

    name = "linear"

    def train(self, inputs: pd.DataFrame, totals: pd.Series) -> Predictor:
        return LinearRegression().fit(inputs, totals).predict


class AverageModel:
    """Always the average total. A useful model must beat this."""

    name = "always the average"

    def train(self, inputs: pd.DataFrame, totals: pd.Series) -> Predictor:
        return lambda matches: np.full(len(matches), totals.mean())

import numpy as np
import pandas as pd
import pytest

from whyfail.adapters.score_models import AverageModel, LightGBMModel, LinearModel

INPUTS = pd.DataFrame({"runs_10": np.arange(40, 100), "wickets_10": np.arange(60) % 5})
TOTALS = 2 * INPUTS["runs_10"] - 5 * INPUTS["wickets_10"] + 10
SMALL = {"num_leaves": 3, "min_child_samples": 5, "n_estimators": 50, "learning_rate": 0.1}


def test_the_linear_model_finds_the_weights():
    predict = LinearModel().train(INPUTS, TOTALS)
    assert predict(INPUTS) == pytest.approx(TOTALS.to_numpy())


def test_the_average_model_ignores_the_inputs():
    predict = AverageModel().train(INPUTS, TOTALS)
    assert predict(INPUTS.head(2)).tolist() == [TOTALS.mean()] * 2


def test_lightgbm_learns_and_gives_the_same_result_twice():
    first, second = (LightGBMModel(1, **SMALL).train(INPUTS, TOTALS)(INPUTS) for _ in range(2))
    assert np.array_equal(first, second)
    assert np.abs(first - TOTALS).mean() < np.abs(TOTALS.mean() - TOTALS).mean() / 3


def test_training_again_does_not_change_an_old_model():
    model = LightGBMModel(1, **SMALL)
    old = model.train(INPUTS, TOTALS)
    before = old(INPUTS)
    model.train(INPUTS, TOTALS + 100)
    assert np.array_equal(old(INPUTS), before)

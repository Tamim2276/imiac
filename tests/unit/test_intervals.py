import numpy as np
import pytest

from whyfail.domain.intervals import mean_interval


def test_the_interval_agrees_with_the_textbook():
    values = np.random.default_rng(1).normal(10, 5, 400)
    low, high = mean_interval(values, seed=1)
    margin = 1.96 * values.std() / np.sqrt(400)
    assert (low, high) == pytest.approx((values.mean() - margin, values.mean() + margin), abs=0.05)


def test_the_same_seed_gives_the_same_interval():
    assert mean_interval([1, 5, 9], seed=3) == mean_interval([1, 5, 9], seed=3)


def test_equal_values_are_certain():
    assert mean_interval([4, 4, 4], seed=1) == (4, 4)

import numpy as np
import pytest

from whyfail.domain.intervals import Difference, difference, mean_interval


def test_the_interval_agrees_with_the_textbook():
    values = np.random.default_rng(1).normal(10, 5, 400)
    low, high = mean_interval(values, seed=1)
    margin = 1.96 * values.std() / np.sqrt(400)
    assert (low, high) == pytest.approx((values.mean() - margin, values.mean() + margin), abs=0.05)


def test_the_same_seed_gives_the_same_interval():
    assert mean_interval([1, 5, 9], seed=3) == mean_interval([1, 5, 9], seed=3)


def test_equal_values_are_certain():
    assert mean_interval([4, 4, 4], seed=1) == (4, 4)


def test_a_difference_agrees_with_the_textbook():
    rng = np.random.default_rng(1)
    before, after = rng.normal(10, 5, 300), rng.normal(12, 5, 200)
    found = difference(before, after)
    assert found.average == pytest.approx(after.mean() - before.mean())
    spread = (299 * before.var(ddof=1) + 199 * after.var(ddof=1)) / 498
    margin = 2 * np.sqrt(spread / 300 + spread / 200)
    assert found.high - found.average == pytest.approx(margin)
    assert found.average - found.low == pytest.approx(margin)
    assert found.is_clear


def test_a_rare_event_that_did_not_happen_is_no_clear_difference():
    """4 times in 31 matches, then never in 23. By pure luck, this happens in 1 of 10 cases."""
    before, after = np.zeros(31), np.zeros(23)
    before[:4] = 1
    assert not difference(before, after).is_clear
    assert difference(before, after + 1).is_clear


@pytest.mark.parametrize(
    ("low", "high", "clear"), [(1, 3, True), (-3, -1, True), (-1, 3, False), (0, 0, False)]
)
def test_a_difference_is_clear_if_0_is_outside(low, high, clear):
    assert Difference(1, low, high).is_clear is clear


def test_equal_groups_do_not_differ():
    assert difference([60, 60, 60], [60, 60]) == Difference(0, 0, 0)

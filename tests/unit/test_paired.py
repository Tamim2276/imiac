from math import isnan

import numpy as np
import pytest

from whyfail.domain.intervals import mean_interval
from whyfail.domain.paired import compare_pairs, grouped_interval, mcnemar

EIGHT = [f"half {number}" for number in range(8)]


def test_right_answers_can_get_lost_and_new_ones_can_come():
    before = [True, True, True, False, False, False, True, False]
    after = [False, False, True, True, False, False, True, False]
    found = compare_pairs(before, after, EIGHT, seed=1, samples=1000)
    assert (found.pairs, found.right_before, found.right_after) == (8, 4, 3)
    assert (found.right_to_wrong, found.wrong_to_right) == (2, 1)
    assert found.change == pytest.approx(-1 / 8)
    assert found.low < found.change < found.high


def test_the_lists_must_fit_together():
    with pytest.raises(ValueError, match="every pair needs"):
        compare_pairs([True], [True, False], ["a", "b"], seed=1, samples=10)
    with pytest.raises(ValueError, match="every pair needs"):
        compare_pairs([], [], [], seed=1, samples=10)


def test_groups_with_one_value_are_the_normal_interval():
    values = np.random.default_rng(1).normal(10, 5, 400)
    grouped = grouped_interval(values, [str(n) for n in range(400)], seed=2, samples=10_000)
    assert grouped == pytest.approx(mean_interval(values, seed=2), abs=0.05)


def test_copies_of_the_same_case_do_not_make_us_more_sure():
    """20 groups with 5 equal values each know only as much as 20 values."""
    values = np.random.default_rng(1).normal(0, 1, 20)
    groups = [str(n) for n in range(20)]
    alone = grouped_interval(values, groups, seed=2, samples=5000)
    copied = grouped_interval(np.repeat(values, 5), np.repeat(groups, 5), seed=2, samples=5000)
    assert copied == pytest.approx(alone)


def test_a_large_group_counts_more():
    low, high = grouped_interval([1] * 9 + [0] * 4, ["big"] * 9 + list("abcd"), 1, 5000)
    assert low == 0  # sometimes the large group is never drawn
    assert high > 0.9


def test_a_few_groups_give_no_interval():
    assert all(isnan(one) for one in grouped_interval([0, 1, 0, 1], list("abcd"), 1, 100))


@pytest.mark.parametrize(
    ("lost", "gained", "p_value"),
    [(0, 0, 1), (3, 3, 1), (1, 0, 1), (5, 0, 0.0625), (6, 0, 0.03125), (10, 2, 0.0385742)],
)
def test_mcnemar_agrees_with_the_binomial_test(lost, gained, p_value):
    assert mcnemar(lost, gained) == pytest.approx(p_value, abs=1e-6)
    assert mcnemar(gained, lost) == mcnemar(lost, gained)

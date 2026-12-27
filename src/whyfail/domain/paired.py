"""Compare two answers to the same cases: which one is right more often, and can it be luck?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, nan

import numpy as np
from numpy.typing import ArrayLike

FEWEST_GROUPS = 5  # with fewer groups, an interval says nothing


@dataclass(frozen=True)
class PairedChange:
    """What happened to the right answers from `before` to `after`.

    `change` is the share of cases that became right, minus the share that became wrong.
    """

    pairs: int
    right_before: int
    right_after: int
    right_to_wrong: int
    wrong_to_right: int
    change: float
    low: float
    high: float


def compare_pairs(
    before: ArrayLike, after: ArrayLike, groups: Sequence[str], seed: int, samples: int
) -> PairedChange:
    """The two lists have the same cases in the same order. A group is a half-season."""
    old, new = np.asarray(before, dtype=bool), np.asarray(after, dtype=bool)
    if not len(old) == len(new) == len(groups) or not len(old):
        raise ValueError("every pair needs an answer before, an answer after and a group")
    moved = new.astype(float) - old.astype(float)
    return PairedChange(
        pairs=len(old),
        right_before=int(old.sum()),
        right_after=int(new.sum()),
        right_to_wrong=int((old & ~new).sum()),
        wrong_to_right=int((~old & new).sum()),
        change=float(moved.mean()),
        **dict(zip(("low", "high"), grouped_interval(moved, groups, seed, samples), strict=True)),
    )


def grouped_interval(
    values: ArrayLike, groups: Sequence[str], seed: int, samples: int
) -> tuple[float, float]:
    """The 95% interval of an average, if the values of a group are not independent.

    It draws whole groups at random ("cluster bootstrap"). The groups can have different sizes.
    """
    values = np.asarray(values, dtype=float)
    names, place = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    if len(names) < FEWEST_GROUPS:
        return nan, nan
    sums, sizes = np.bincount(place, weights=values), np.bincount(place)
    draws = np.random.default_rng(seed).integers(0, len(names), (samples, len(names)))
    averages = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(averages, [2.5, 97.5])
    return float(low), float(high)


def mcnemar(right_to_wrong: int, wrong_to_right: int) -> float:
    """The p-value of McNemar's exact test: is one direction more common than the other?

    Only the answers that changed count. By pure luck, both directions are equally likely. The test
    needs every case only once, and it does not know that cases share matches.
    """
    changed = right_to_wrong + wrong_to_right
    fewer = min(right_to_wrong, wrong_to_right)
    one_side = sum(comb(changed, count) for count in range(fewer + 1)) / 2**changed
    return min(1.0, 2 * one_side)

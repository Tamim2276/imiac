"""How sure are we about an average? The answer is a 95% interval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

_FOR_95_PERCENT = 2.0  # from the t-test, for about 60 values or more


def mean_interval(values: ArrayLike, seed: int, samples: int = 10_000) -> tuple[float, float]:
    """Draw the values again and again at random ("bootstrap"), and see how the average moves."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class Difference:
    """How much an average moved, with its 95% interval."""

    average: float
    low: float
    high: float

    @property
    def is_clear(self) -> bool:
        """If the interval includes 0, the difference can be just luck."""
        return self.low > 0 or self.high < 0


def difference(before: ArrayLike, after: ArrayLike) -> Difference:
    """The average of `after` minus the average of `before`. Both need at least two values.

    This is the t-test. Both groups together show how much the values usually differ. If we used
    each group alone, a rare event that by luck never happens in `after` would be a clear change.
    """
    groups = [np.asarray(values, dtype=float) for values in (before, after)]
    sizes = np.array([len(values) for values in groups])
    moved = groups[1].mean() - groups[0].mean()
    spread = sum(len(values) * values.var() for values in groups) / (sizes.sum() - 2)
    half = _FOR_95_PERCENT * np.sqrt(spread * (1 / sizes).sum())
    return Difference(float(moved), float(moved - half), float(moved + half))

"""How sure are we about an average? The answer is a 95% interval."""

import numpy as np
from numpy.typing import ArrayLike


def mean_interval(values: ArrayLike, seed: int, samples: int = 10_000) -> tuple[float, float]:
    """Draw the values again and again at random ("bootstrap"), and see how the average moves."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)

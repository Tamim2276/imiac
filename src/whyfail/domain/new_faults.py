"""Stage 2: the new faults. They follow the error types of Jenga, see `configs/new_faults`.

Like the four bugs, they never touch the final total of a match. Every row gets one random number,
and it is hit if this number is below the size. So a larger size hits the same rows and some more.
A wrong value always keeps the type of its column.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from whyfail.domain.causes import FaultyPart
from whyfail.domain.innings import BALL_KEY, Matches

UNKNOWN = "unknown"
# The letters that Jenga replaces.
BROKEN_LETTERS = str.maketrans("aAeEoOuU", "áÁéÉớỚúÚ")
_OF_THE_BALLS = ("runs", "wicket")


class ErrorType(StrEnum):
    """The names of Jenga."""

    MISSING = "MissingValues"
    SWAPPED = "SwappedValues"
    OTHER_NAME = "CategoricalShift"
    NOISE = "GaussianNoise"
    SCALED = "Scaling"
    BROKEN_LETTERS = "BrokenCharacters"


class Unit(StrEnum):
    """What the size of a fault counts."""

    BALLS = "balls"
    WICKETS = "wickets"
    MATCHES = "matches"


@dataclass(frozen=True)
class NewFault:
    """`part` is the wrong column. Any answer in `faulty_part` names it rightly."""

    name: str
    error: ErrorType
    part: str
    faulty_part: tuple[FaultyPart, ...]
    swap_with: str | None = None

    @property
    def unit(self) -> Unit:
        if self.part not in _OF_THE_BALLS:
            return Unit.MATCHES
        only_wickets = self.part == "wicket" and self.error is ErrorType.MISSING
        return Unit.WICKETS if only_wickets else Unit.BALLS


@dataclass(frozen=True)
class FaultValues:
    """`noise`: the smallest and the largest noise, in standard deviations of the column."""

    scale_by: int
    noise: tuple[float, float]


def find_hits(matches: Matches, fault: NewFault, size: float, seed: int) -> np.ndarray:
    """Which rows are hit? The rows are the balls in their order, or the matches."""
    table = _table_of(matches, fault)
    hit = np.random.default_rng(seed).random(len(table)) < size
    return hit & table["wicket"].to_numpy() if fault.unit is Unit.WICKETS else hit


def add_new_fault(
    matches: Matches, fault: NewFault, hit: np.ndarray, values: FaultValues, seed: int
) -> Matches:
    """Return a broken copy. If names are wrong, the averages must be looked up again after this."""
    table = _table_of(matches, fault)
    damaged = _ERRORS[fault.error](table, fault, hit, values, np.random.default_rng([seed, 1]))
    if fault.unit is Unit.MATCHES:
        return Matches(damaged, matches.balls)
    return Matches(matches.innings, damaged)


def break_letters(text: str) -> str:
    return text.translate(BROKEN_LETTERS)


def _table_of(matches: Matches, fault: NewFault) -> pd.DataFrame:
    if fault.unit is Unit.MATCHES:
        return matches.innings
    return matches.balls.sort_values(BALL_KEY, ignore_index=True)


def _missing(
    table: pd.DataFrame, fault: NewFault, hit: np.ndarray, _values: FaultValues, _rng: object
) -> pd.DataFrame:
    empty = UNKNOWN if fault.unit is Unit.MATCHES else False
    return table.assign(**{fault.part: table[fault.part].mask(hit, empty)})


def _swapped(
    table: pd.DataFrame, fault: NewFault, hit: np.ndarray, _values: FaultValues, _rng: object
) -> pd.DataFrame:
    one, other = table[fault.part], table[fault.swap_with]
    return table.assign(**{fault.part: one.mask(hit, other), fault.swap_with: other.mask(hit, one)})


def _other_name(
    table: pd.DataFrame,
    fault: NewFault,
    hit: np.ndarray,
    _values: FaultValues,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Every name becomes one other name that exists. In Jenga, some names stay. Here none does."""
    names = rng.permutation(np.unique(table[fault.part]))
    others = dict(zip(names, np.roll(names, 1), strict=True))
    old = table[fault.part]
    return table.assign(**{fault.part: old.mask(hit, old.map(others)).astype(old.dtype)})


def _noise(
    table: pd.DataFrame,
    fault: NewFault,
    hit: np.ndarray,
    values: FaultValues,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """The number stays a whole number. Like in Jenga, it can be below 0."""
    old = table[fault.part]
    spread = rng.uniform(*values.noise) * old.std(ddof=0)
    noisy = (old + rng.normal(0, spread, len(old))).round().astype(old.dtype)
    return table.assign(**{fault.part: old.mask(hit, noisy)})


def _scaled(
    table: pd.DataFrame, fault: NewFault, hit: np.ndarray, values: FaultValues, _rng: object
) -> pd.DataFrame:
    old = table[fault.part]
    return table.assign(**{fault.part: old.mask(hit, old * values.scale_by)})


def _broken_letters(
    table: pd.DataFrame, fault: NewFault, hit: np.ndarray, _values: FaultValues, _rng: object
) -> pd.DataFrame:
    old = table[fault.part]
    return table.assign(**{fault.part: old.mask(hit, old.map(break_letters))})


_ERRORS: dict[ErrorType, Callable[..., pd.DataFrame]] = {
    ErrorType.MISSING: _missing,
    ErrorType.SWAPPED: _swapped,
    ErrorType.OTHER_NAME: _other_name,
    ErrorType.NOISE: _noise,
    ErrorType.SCALED: _scaled,
    ErrorType.BROKEN_LETTERS: _broken_letters,
}

"""The four bugs. They make good ball data wrong, but they never touch the final total of a match.

`size` is the share of the balls (or wickets) that are hit, from 0 to 1. Every ball gets one random
number, and it is hit if this number is below the size. So the same seed always hits the same
balls, and a larger size hits these balls and some more.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from whyfail.domain.causes import Bug
from whyfail.domain.innings import BALL_KEY


def add_bug(balls: pd.DataFrame, bug: Bug, size: float, seed: int) -> pd.DataFrame:
    """Return a broken copy of the balls."""
    in_order = balls.sort_values(BALL_KEY, ignore_index=True)
    hit = np.random.default_rng(seed).random(len(in_order)) < size
    return _BUGS[bug](in_order, hit)


def _missing_balls(balls: pd.DataFrame, hit: np.ndarray) -> pd.DataFrame:
    """Some balls never arrive. Clue: fewer than 60 legal balls after 10 overs."""
    return _renumber(balls[~hit])


def _repeated_balls(balls: pd.DataFrame, hit: np.ndarray) -> pd.DataFrame:
    """Some balls arrive twice. Clue: more than 60 legal balls after 10 overs."""
    return _renumber(balls.loc[balls.index.repeat(1 + hit)])


def _lost_runs(balls: pd.DataFrame, hit: np.ndarray) -> pd.DataFrame:
    """The runs of the batter are lost and become 0. Clue: too many balls without a run."""
    return balls.assign(runs=balls["runs"].where(~hit, balls["extras"]))


def _repeated_wickets(balls: pd.DataFrame, hit: np.ndarray) -> pd.DataFrame:
    """A wicket is also written on the next ball. Clue: too many wickets for so few batters."""
    again = (balls["wicket"] & hit).groupby(balls["match"]).shift(fill_value=False)
    return balls.assign(wicket=balls["wicket"] | again)


def _renumber(balls: pd.DataFrame) -> pd.DataFrame:
    """Count the balls of every over from 1 again, so that the numbers do not show a gap."""
    ball = balls.groupby(["match", "over"]).cumcount() + 1
    return balls.assign(ball=ball).reset_index(drop=True)


_BUGS: dict[Bug, Callable[[pd.DataFrame, np.ndarray], pd.DataFrame]] = {
    Bug.MISSING_BALLS: _missing_balls,
    Bug.REPEATED_BALLS: _repeated_balls,
    Bug.LOST_RUNS: _lost_runs,
    Bug.REPEATED_WICKETS: _repeated_wickets,
}

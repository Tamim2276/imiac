"""Numbers that describe one match. They are counted from the data of a case.

Every bug breaks one law of cricket, so a careful check can find it:
    An over has 6 legal balls. With missing or repeated balls, it has fewer or more.
    A wicket brings a new batter. With repeated wickets, there are too few batters.
    The batters change ends only after a run. With lost runs, another batter is suddenly there
    after a ball without a run.
A real change breaks none of these laws. It shows in the final total, which is always right.
"""

from enum import StrEnum

import pandas as pd

from whyfail.domain.causes import Bug
from whyfail.domain.innings import BALL_KEY, state_after_10


class Measure(StrEnum):
    """The final total, and what happened in the first 10 overs."""

    TOTAL = "total"
    LEGAL_BALLS = "legal_balls_10"
    WICKETS = "wickets_10"
    BATTERS = "batters_10"
    SWAPS_WITHOUT_RUN = "swaps_without_run_10"


CLUE_OF_A_CHANGE = (Measure.TOTAL,)
CLUES_OF_BUGS = {
    Bug.MISSING_BALLS: (Measure.LEGAL_BALLS,),
    Bug.REPEATED_BALLS: (Measure.LEGAL_BALLS,),
    Bug.LOST_RUNS: (Measure.SWAPS_WITHOUT_RUN,),
    Bug.REPEATED_WICKETS: (Measure.WICKETS, Measure.BATTERS),
}


def measure_matches(innings: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    """One row for each match, and one column for each measure."""
    state = state_after_10(balls)
    return pd.DataFrame(
        {
            Measure.TOTAL: innings.set_index("match")["total"],
            Measure.LEGAL_BALLS: state["legal_balls_10"],
            Measure.WICKETS: state["wickets_10"],
            Measure.BATTERS: balls.groupby("match")["batter"].nunique(),
            Measure.SWAPS_WITHOUT_RUN: _swaps_without_run(balls),
        }
    )


def _swaps_without_run(balls: pd.DataFrame) -> pd.Series:
    """How often another batter faces the next ball of an over, although nothing happened."""
    ordered = balls.sort_values(BALL_KEY, ignore_index=True)
    following = ordered.shift(-1)
    same_over = ordered["match"].eq(following["match"]) & ordered["over"].eq(following["over"])
    nothing_happened = ordered["runs"].eq(0) & ~ordered["wicket"]
    swapped = same_over & nothing_happened & ordered["batter"].ne(following["batter"])
    return swapped.groupby(ordered["match"]).sum()

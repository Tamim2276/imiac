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
    """`_10` means: in the first 10 overs."""

    TOTAL = "total"
    PREDICTED = "predicted"
    PREDICTION_ERROR = "prediction_error"
    RUNS = "runs_10"
    RUNS_LATER = "runs_after_10"
    WICKETS = "wickets_10"
    BATTERS = "batters_10"
    LEGAL_BALLS = "legal_balls_10"
    EXTRA_BALLS = "extra_balls_10"
    BALLS_WITHOUT_RUN = "balls_without_run_10"
    FOURS_AND_SIXES = "fours_and_sixes_10"
    SWAPS_WITHOUT_RUN = "swaps_without_run_10"


# An agent reads these texts. They say what is counted, and never what is normal.
MEANINGS = {
    Measure.TOTAL: "final total after 20 overs",
    Measure.PREDICTED: "final total that the model predicted",
    Measure.PREDICTION_ERROR: "predicted minus total",
    Measure.RUNS: "runs in the first 10 overs",
    Measure.RUNS_LATER: "total minus runs_10",
    Measure.WICKETS: "wickets in the first 10 overs",
    Measure.BATTERS: "different batters who faced a ball in the first 10 overs",
    Measure.LEGAL_BALLS: "balls in the first 10 overs, without wides and no-balls",
    Measure.EXTRA_BALLS: "wides and no-balls in the first 10 overs",
    Measure.BALLS_WITHOUT_RUN: "balls without any run in the first 10 overs",
    Measure.FOURS_AND_SIXES: "balls with 4 or more runs in the first 10 overs",
    Measure.SWAPS_WITHOUT_RUN: (
        "how often another batter faces the next ball of the same over,"
        " although the ball before had no run and no wicket"
    ),
}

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
    by_match = innings.set_index("match")
    return pd.DataFrame(
        {
            Measure.TOTAL: by_match["total"],
            Measure.PREDICTED: by_match["predicted"],
            Measure.PREDICTION_ERROR: by_match["predicted"] - by_match["total"],
            Measure.RUNS: state["runs_10"],
            Measure.RUNS_LATER: by_match["total"] - state["runs_10"],
            Measure.WICKETS: state["wickets_10"],
            Measure.BATTERS: balls.groupby("match")["batter"].nunique(),
            Measure.LEGAL_BALLS: state["legal_balls_10"],
            Measure.EXTRA_BALLS: state["balls_10"] - state["legal_balls_10"],
            Measure.BALLS_WITHOUT_RUN: balls["runs"].eq(0).groupby(balls["match"]).sum(),
            Measure.FOURS_AND_SIXES: balls["runs"].ge(4).groupby(balls["match"]).sum(),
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

"""From balls to innings: the state of a match after 10 overs, and the final total.

The balls table has one row per ball of a first innings:
    match, over (1 to 20), ball (1, 2, 3 ... in the order bowled), batter, bowler,
    runs (all runs of the ball), extras (the part that the batter did not score),
    legal (False for a wide or a no-ball), wicket
"""

from dataclasses import dataclass

import pandas as pd

FULL_OVERS = 20
STATE_OVERS = 10
ALL_OUT = 10
BALL_KEY = ["match", "over", "ball"]


@dataclass(frozen=True, eq=False)
class Matches:
    """Some matches: one row for each innings, and the balls of the first 10 overs."""

    innings: pd.DataFrame
    balls: pd.DataFrame


def state_after_10(balls: pd.DataFrame) -> pd.DataFrame:
    """One row per match with what the score model may know after 10 overs."""
    early = balls[balls["over"] <= STATE_OVERS]
    late_part = early[early["over"] > STATE_OVERS // 2]
    by_match = early.groupby("match")
    state = pd.DataFrame(
        {
            "runs_10": by_match["runs"].sum(),
            "wickets_10": by_match["wicket"].sum(),
            "runs_6_to_10": late_part.groupby("match")["runs"].sum(),
            "balls_10": by_match.size(),
            "legal_balls_10": by_match["legal"].sum(),
        }
    )
    return state.fillna(0).astype(int)


def final_state(balls: pd.DataFrame) -> pd.DataFrame:
    """One row per match with the final total, the wickets and the number of overs."""
    by_match = balls.groupby("match")
    return pd.DataFrame(
        {
            "total": by_match["runs"].sum(),
            "wickets": by_match["wicket"].sum(),
            "overs": by_match["over"].max(),
        }
    ).astype(int)

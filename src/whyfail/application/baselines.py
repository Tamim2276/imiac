"""Simple methods without an LLM. The agents must be compared with something.

The fixed rules were written before the bugs. Do not change them, or the comparison is not fair.
They check single values, rows and overs, as normal data checks do.
"""

from collections.abc import Collection

from whyfail.domain.causes import Cause
from whyfail.domain.innings import ALL_OUT, BALL_KEY, FULL_OVERS, Matches

LEGAL_BALLS_IN_AN_OVER = 6
MOST_RUNS_FROM_ONE_BALL = 7  # a six from a no-ball


def broken_rules(matches: Matches, known_names: Collection[str], tolerance: float) -> list[str]:
    """The rules that more than `tolerance` of the balls, overs or matches break.

    A few odd values are normal. For example, umpires sometimes count an over wrongly.
    """
    balls, innings = matches.balls, matches.innings
    possible = (
        balls["over"].between(1, FULL_OVERS)
        & (balls["ball"] >= 1)
        & balls["runs"].between(0, MOST_RUNS_FROM_ONE_BALL)
        & balls["extras"].between(0, balls["runs"])
    )
    legal_balls = balls.groupby(["match", "over"])["legal"].sum()
    names = innings[["batting_team", "bowling_team", "venue"]]
    broken = {
        "missing values": balls.isna().any(axis=1),
        "repeated rows": balls.duplicated(BALL_KEY),
        "impossible values": ~possible,
        "an over without 6 legal balls": legal_balls != LEGAL_BALLS_IN_AN_OVER,
        "more than 10 wickets": balls.groupby("match")["wicket"].sum() > ALL_OUT,
        "unknown names": ~names.isin(known_names).all(axis=1),
    }
    return [rule for rule, rows in broken.items() if rows.mean() > tolerance]


def cause_from_rules(rules: Collection[str]) -> Cause:
    """A broken rule means that the data broke. Otherwise, only the game can have changed."""
    return Cause.DATA_BROKE if rules else Cause.GAME_CHANGED

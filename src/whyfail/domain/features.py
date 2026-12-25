"""What the score model knows after 10 overs.

Three inputs come from the match itself. Three more are averages from earlier days:
how many runs a first innings usually has at this ground, for this batting team, and
against this bowling team. The season is not an input.
"""

import pandas as pd

STATE = ["runs_10", "wickets_10", "runs_6_to_10"]
AVERAGES = {
    "venue_average": "venue",
    "batting_average": "batting_team",
    "bowling_average": "bowling_team",
}
FEATURES = [*STATE, *AVERAGES]
TARGET = "total"


def add_averages(innings: pd.DataFrame, prior_matches: int) -> pd.DataFrame:
    """Add the three averages. They use earlier days of the same league only.

    With few matches an average is mostly luck. So every ground and team starts with
    `prior_matches` made-up matches that have the league average.
    On the first day of a league there is no average yet, so the values are missing.
    """
    league = _earlier_totals(innings, ["league"])
    league_average = league["sum"] / league["size"]
    result = innings.copy()
    for name, column in AVERAGES.items():
        own = _earlier_totals(innings, ["league", column])
        prior_runs = prior_matches * league_average
        result[name] = (own["sum"] + prior_runs) / (own["size"] + prior_matches)
    return result


def _earlier_totals(innings: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """For every match: number and sum of the totals of its group on earlier days."""
    by_day = innings.groupby([*group, "date"])[TARGET].agg(["size", "sum"])
    earlier = by_day.groupby(level=group).cumsum() - by_day
    return innings[[*group, "date"]].join(earlier, on=[*group, "date"])[["size", "sum"]]

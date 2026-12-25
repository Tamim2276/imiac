"""Cut every season into two halves, and see in which ones the old score model was right.

A half-season has enough matches to see a direction, and there are enough of them for many cases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd

from whyfail.application.leagues import League
from whyfail.application.match_bugs import Alert, measure_alert
from whyfail.application.ports import Predictor
from whyfail.application.score_errors import find_errors
from whyfail.domain.innings import Matches
from whyfail.domain.intervals import mean_interval

# With fewer draws, a limit very close to 0 falls on one side or the other just by luck.
DRAWS = 100_000


class Kind(StrEnum):
    """Was the old model right?"""

    CHANGED = "changed"  # clearly too low or too high: the 95% interval does not include 0
    NORMAL = "normal"  # not clearly off, and close to 0
    UNCLEAR = "unclear"  # between the two. Only practice cases use these


@dataclass(frozen=True, eq=False)
class HalfSeason:
    """`low` and `high` are the 95% interval of the direction."""

    league: str
    season: int
    half: int
    matches: Matches
    alert: Alert
    low: float
    high: float
    kind: Kind

    @property
    def name(self) -> str:
        return f"{self.league} {self.season} H{self.half}"


def find_half_seasons(
    leagues: Mapping[str, League],
    old_models: Mapping[str, Sequence[int]],
    normal_limit: float,
    seed: int,
) -> dict[str, HalfSeason]:
    """All half-seasons that the old models did not learn from, in the order of time.

    `old_models` has the first and the last season that the old model of a league learned from.
    A normal half-season must be less than `normal_limit` runs away from 0.
    """
    found = {}
    for league_name, league in leagues.items():
        seasons = league.matches.innings["season"]
        for season in sorted(seasons[seasons > old_models[league_name][1]].unique()):
            for half, matches in enumerate(cut_into_halves(league.season(season)), start=1):
                alert, low, high, kind = _judge(matches, league.predict, normal_limit, seed)
                one = HalfSeason(league_name, int(season), half, matches, alert, low, high, kind)
                found[one.name] = one
    return found


def cut_into_halves(season: Matches) -> tuple[Matches, Matches]:
    """The first and the second half of the matches, by date."""
    innings = season.innings.sort_values(["date", "match"])
    middle = len(innings) // 2
    return _part(season, innings.iloc[:middle]), _part(season, innings.iloc[middle:])


def interval_of_direction(errors: pd.Series, seed: int) -> tuple[float, float]:
    """The 95% interval. If it does not include 0, the model is clearly too low or too high."""
    return mean_interval(errors, seed, DRAWS)


def normal_before(halves: Mapping[str, HalfSeason], half: HalfSeason) -> list[HalfSeason]:
    """The normal half-seasons of the same league before this one, in the order of time."""
    return [
        other
        for other in halves.values()
        if other.kind is Kind.NORMAL
        and other.league == half.league
        and (other.season, other.half) < (half.season, half.half)
    ]


def table_of_halves(halves: Mapping[str, HalfSeason]) -> pd.DataFrame:
    """One row for each half-season."""
    return pd.DataFrame(
        {
            "half": half.name,
            "matches": len(half.matches.innings),
            "average_total": half.matches.innings["total"].mean(),
            "average_error": half.alert.average_error,
            "direction": half.alert.direction,
            "low": half.low,
            "high": half.high,
            "kind": half.kind,
        }
        for half in halves.values()
    )


def _part(season: Matches, innings: pd.DataFrame) -> Matches:
    return Matches(innings, season.balls[season.balls["match"].isin(innings["match"])])


def _judge(
    matches: Matches, predict: Predictor, normal_limit: float, seed: int
) -> tuple[Alert, float, float, Kind]:
    low, high = interval_of_direction(find_errors(matches.innings, predict), seed)
    alert = measure_alert(matches, predict)
    if low > 0 or high < 0:
        return alert, low, high, Kind.CHANGED
    close = abs(alert.direction) < normal_limit
    return alert, low, high, Kind.NORMAL if close else Kind.UNCLEAR

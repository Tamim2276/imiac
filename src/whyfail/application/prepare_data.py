"""Turn matches into two clean tables: `balls` and `innings`.

Only normal first innings stay: 20 overs were possible, and the match had a result.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import pandas as pd

from whyfail.application.ports import BallRecord, MatchRecord
from whyfail.domain.innings import ALL_OUT, BALL_KEY, FULL_OVERS, final_state, state_after_10

KEPT = "kept"
NO_RESULT = "no result"
RAIN_RULE = "rain rule used"
SHORTENED = "shortened"
STATUSES = [NO_RESULT, RAIN_RULE, SHORTENED, KEPT]


class DataError(Exception):
    """The data breaks a rule that clean data must follow."""


@dataclass(frozen=True)
class Names:
    """For each league: old name -> the name that we use."""

    teams: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    venues: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def team(self, league: str, name: str) -> str:
        return self.teams.get(league, {}).get(name, name)

    def venue(self, league: str, name: str) -> str:
        return self.venues.get(league, {}).get(name, name)


@dataclass(frozen=True)
class PreparedData:
    """`counts` says how many matches of each league were removed, and why."""

    balls: pd.DataFrame
    innings: pd.DataFrame
    counts: pd.DataFrame


def prepare(matches: Iterable[MatchRecord], names: Names) -> PreparedData:
    matches = sorted(matches, key=lambda m: (m.league, m.date, m.match))
    normal = [match for match in matches if status(match) == KEPT]
    balls = _balls_table(normal)
    innings = _innings_table(normal, balls, names, _season_years(matches))
    problems = [*_find_name_problems(normal, names), *find_problems(normal, balls, innings)]
    if problems:
        raise DataError("\n".join(problems))
    return PreparedData(balls, innings, _count(matches))


def status(match: MatchRecord) -> str:
    """Say why a match must be removed, or that it is kept."""
    if not match.has_result:
        return NO_RESULT
    if match.rain_rule:
        return RAIN_RULE
    if match.target_overs != FULL_OVERS:
        return SHORTENED
    return KEPT


def find_problems(
    matches: Iterable[MatchRecord], balls: pd.DataFrame, innings: pd.DataFrame
) -> list[str]:
    """Check the tables against the rules of cricket and against the official targets."""
    problems = []
    if balls.isna().any(axis=None) or innings.isna().any(axis=None):
        problems.append("there are missing values")
    if balls.duplicated(BALL_KEY).any():
        problems.append("a ball appears twice")
    if innings["match"].duplicated().any():
        problems.append("a match appears twice")

    final = innings.set_index("match")
    targets = pd.Series({match.match: match.target for match in matches})
    checks = {
        "the total is not the target minus 1": final["total"] + 1 != targets.loc[final.index],
        "the innings ended too early": (final["overs"] < FULL_OVERS) & (final["wickets"] < ALL_OUT),
        "there are more than 20 overs": final["overs"] > FULL_OVERS,
        "there are more than 10 wickets": final["wickets"] > ALL_OUT,
        "a team plays against itself": final["batting_team"] == final["bowling_team"],
    }
    for text, wrong in checks.items():
        if wrong.any():
            problems.append(f"{text}: {', '.join(final.index[wrong][:5])}")
    return problems


def _find_name_problems(matches: Iterable[MatchRecord], names: Names) -> list[str]:
    """Two teams of one season must never get the same name."""
    pairs = {
        (m.league, m.season_name, names.team(m.league, team), team)
        for m in matches
        for team in (m.batting_team, m.bowling_team)
    }
    seen: dict[tuple[str, str, str], str] = {}
    problems = []
    for league, season, name, team in sorted(pairs):
        other = seen.setdefault((league, season, name), team)
        if other != team:
            problems.append(f"{league} {season}: {other} and {team} both became {name}")
    return problems


def _season_years(matches: Iterable[MatchRecord]) -> dict[tuple[str, str], int]:
    """A season gets the year of its last match. So `2007/08` becomes 2008."""
    years: dict[tuple[str, str], int] = {}
    for match in matches:
        key = (match.league, match.season_name)
        years[key] = max(years.get(key, 0), match.date.year)
    if len({(league, year) for (league, _), year in years.items()}) != len(years):
        raise DataError("two seasons of one league ended in the same year")
    return years


def _balls_table(matches: Iterable[MatchRecord]) -> pd.DataFrame:
    rows = [(match.match, *ball) for match in matches for ball in match.balls]
    return pd.DataFrame(rows, columns=["match", *BallRecord._fields])


def _innings_table(
    matches: Iterable[MatchRecord],
    balls: pd.DataFrame,
    names: Names,
    years: Mapping[tuple[str, str], int],
) -> pd.DataFrame:
    about = pd.DataFrame(
        {
            "match": m.match,
            "league": m.league,
            "season": years[m.league, m.season_name],
            "date": pd.Timestamp(m.date),
            "venue": names.venue(m.league, m.venue),
            "batting_team": names.team(m.league, m.batting_team),
            "bowling_team": names.team(m.league, m.bowling_team),
        }
        for m in matches
    )
    return about.join(state_after_10(balls), on="match").join(final_state(balls), on="match")


def _count(matches: Iterable[MatchRecord]) -> pd.DataFrame:
    """One row per league: how many matches were found, removed and kept."""
    table = pd.DataFrame([(m.league, status(m)) for m in matches], columns=["league", "status"])
    counts = pd.crosstab(table["league"], table["status"]).reindex(columns=STATUSES, fill_value=0)
    counts.insert(0, "found", counts.sum(axis=1))
    return counts.rename_axis(columns=None).reset_index()


def season_averages(innings: pd.DataFrame) -> pd.DataFrame:
    """The average first innings of every season."""
    return (
        innings.groupby(["league", "season"])
        .agg(
            matches=("match", "size"),
            average_total=("total", "mean"),
            average_runs_10=("runs_10", "mean"),
            average_wickets_10=("wickets_10", "mean"),
        )
        .round(1)
        .reset_index()
    )

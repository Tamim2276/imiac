"""Check the clean tables that were built from the real Cricsheet files."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from whyfail.adapters.cricsheet_source import CricsheetSource
from whyfail.adapters.settings import load_case_settings, load_data_settings
from whyfail.application.baselines import broken_rules
from whyfail.application.prepare_data import Names, prepare
from whyfail.domain.innings import STATE_OVERS, Matches
from whyfail.domain.intervals import difference
from whyfail.domain.measures import Measure, measure_matches

ROOT = Path(__file__).parents[2]
SETTINGS = load_data_settings(ROOT / "configs/data.yaml")
FILES = [ROOT / source.file for source in SETTINGS.sources.values()]

pytestmark = pytest.mark.skipif(
    not all(file.exists() for file in FILES), reason="the raw files are not on this computer"
)


@pytest.fixture(scope="module")
def matches():
    return [
        match
        for league, source in SETTINGS.sources.items()
        for match in CricsheetSource(league, ROOT / source.file, source.sha256).read()
    ]


@pytest.fixture(scope="module")
def data(matches):
    return prepare(matches, Names(SETTINGS.teams, SETTINGS.venues))


def test_every_match_was_found(matches):
    assert Counter(match.league for match in matches) == {"IPL": 1243, "BPL": 469}


def test_every_rename_is_used(matches):
    """A misspelled old name in the config would silently do nothing."""
    for league in SETTINGS.sources:
        teams = {t for m in matches if m.league == league for t in (m.batting_team, m.bowling_team)}
        venues = {m.venue for m in matches if m.league == league}
        assert set(SETTINGS.teams[league]) <= teams
        assert set(SETTINGS.venues[league]) <= venues


def test_teams_and_seasons(data):
    ipl = data.innings[data.innings["league"] == "IPL"]
    bpl = data.innings[data.innings["league"] == "BPL"]
    assert sorted(ipl["season"].unique()) == list(range(2008, 2027))
    assert set(bpl["batting_team"]) | set(bpl["bowling_team"]) == {
        "Barishal", "Chattogram", "Cumilla", "Dhaka", "Khulna",
        "Noakhali", "Rajshahi", "Rangpur", "Sylhet",
    }  # fmt: skip
    teams = ipl.groupby("season")["batting_team"].nunique()
    assert (teams[2010], teams[2011], teams[2021], teams[2022]) == (8, 10, 8, 10)


def test_almost_every_match_has_60_legal_balls_in_10_overs(data):
    """Umpires sometimes count wrongly, but very rarely."""
    legal = data.innings["legal_balls_10"]
    assert (legal != 60).mean() < 0.005
    assert legal.between(59, 61).all()


def test_the_fixed_rules_are_quiet_in_every_clean_season(data):
    """Otherwise they would call a real change a data fault.

    Like the study, this looks at the first 10 overs. Later, an innings can end inside an over.
    """
    tolerance = load_case_settings(ROOT / "configs/cases.yaml").rule_tolerance
    names = set(data.innings[["batting_team", "bowling_team", "venue"]].stack())
    early = data.balls[data.balls["over"] <= STATE_OVERS]
    seasons = data.innings.groupby(["league", "season"])
    assert len(seasons) == 31
    for season, innings in seasons:
        balls = early[early["match"].isin(innings["match"])]
        assert broken_rules(Matches(innings, balls), names, tolerance) == [], season


def test_a_real_change_of_the_game_breaks_no_law_of_cricket(data):
    """Compare every season with all later ones of the same league.

    The runs often differ clearly, but never the legal balls, and never the end changes without a
    run. A batter can stay after a wicket if the partner was run out. In some seasons this happens
    more often, but it is always rare. With the bug, it is at least 0.3 times per match.
    """
    clear, pairs = Counter(), 0
    early = data.balls[data.balls["over"] <= STATE_OVERS]
    for _, innings in data.innings.groupby("league"):
        balls = early[early["match"].isin(innings["match"])]
        season = innings.set_index("match")["season"]
        by_season = measure_matches(innings.assign(predicted=0), balls).groupby(season)
        assert by_season[Measure.STAYS_AFTER_WICKET].mean().max() < 0.15
        for before, after in combinations([matches for _, matches in by_season], 2):
            pairs += 1
            clear.update(one for one in Measure if difference(before[one], after[one]).is_clear)
    assert (pairs, clear[Measure.RUNS]) == (237, 103)
    assert (clear[Measure.LEGAL_BALLS], clear[Measure.SWAPS_WITHOUT_RUN]) == (0, 0)

import pytest
from fakes import AverageRunsModel, make_matches

from whyfail.application.half_seasons import (
    Kind,
    cut_into_halves,
    find_half_seasons,
    normal_before,
    table_of_halves,
)
from whyfail.application.leagues import make_leagues

# 80 more runs came after 10 overs. Later it is 88, and then 100. In single matches there is
# luck: 15 runs more or fewer.
SEASONS = {2011: 80, 2012: 80, 2013: 80, 2014: 88, 2015: 100, 2016: 80}
OLD_MODELS = {"IPL": (2011, 2012)}


@pytest.fixture(scope="module")
def halves():
    matches = make_matches(SEASONS, matches=20, luck=15)
    leagues = make_leagues(matches.innings, matches.balls, AverageRunsModel(), OLD_MODELS)
    return find_half_seasons(leagues, OLD_MODELS, normal_limit=6, seed=1)


def test_all_seasons_after_the_training_are_cut(halves):
    assert list(halves) == [
        *["IPL 2013 H1", "IPL 2013 H2", "IPL 2014 H1", "IPL 2014 H2"],
        *["IPL 2015 H1", "IPL 2015 H2", "IPL 2016 H1", "IPL 2016 H2"],
    ]
    assert all(name == half.name for name, half in halves.items())


def test_the_halves_follow_the_dates():
    season = make_matches({2020: 80}, matches=7)
    mixed = season.innings.sample(frac=1, random_state=1)
    first, second = cut_into_halves(type(season)(mixed, season.balls))
    assert (len(first.innings), len(second.innings)) == (3, 4)
    assert first.innings["date"].max() < second.innings["date"].min()
    assert set(first.balls["match"]) == set(first.innings["match"])
    assert not set(first.balls["match"]) & set(second.innings["match"])


def test_the_kind_depends_on_the_direction(halves):
    kinds = {name: half.kind for name, half in halves.items()}
    assert kinds["IPL 2013 H1"] is Kind.NORMAL
    assert halves["IPL 2014 H1"].alert.direction == pytest.approx(-8)
    assert halves["IPL 2014 H1"].low < 0 < halves["IPL 2014 H1"].high
    assert kinds["IPL 2014 H1"] is Kind.UNCLEAR  # not surely off, but too far from 0
    assert halves["IPL 2015 H1"].high < 0
    assert kinds["IPL 2015 H1"] is Kind.CHANGED


def test_normal_halves_before_a_half(halves):
    def before(name):
        return [half.name for half in normal_before(halves, halves[name])]

    assert before("IPL 2013 H1") == []
    assert before("IPL 2013 H2") == ["IPL 2013 H1"]
    assert before("IPL 2015 H2") == ["IPL 2013 H1", "IPL 2013 H2"]
    assert before("IPL 2016 H2") == ["IPL 2013 H1", "IPL 2013 H2", "IPL 2016 H1"]


def test_normal_halves_come_from_the_same_league():
    matches = make_matches(SEASONS, matches=20, luck=15)
    number = matches.innings["match"].str[-2:].astype(int)
    leagues_of_matches = (number < 10).map({True: "IPL", False: "BPL"})
    innings = matches.innings.assign(league=leagues_of_matches)
    old_models = {"IPL": (2011, 2012), "BPL": (2011, 2012)}
    leagues = make_leagues(innings, matches.balls, AverageRunsModel(), old_models)
    halves = find_half_seasons(leagues, old_models, normal_limit=6, seed=1)
    before = normal_before(halves, halves["BPL 2016 H1"])
    assert {half.league for half in before} == {"BPL"}


def test_the_table_has_a_row_for_every_half(halves):
    table = table_of_halves(halves).set_index("half")
    assert table.loc["IPL 2015 H1", "kind"] == "changed"
    assert table.loc["IPL 2015 H1", "direction"] == pytest.approx(-20)
    assert table.loc["IPL 2015 H1", "matches"] == 10

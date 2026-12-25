import pytest
from fakes import AverageRunsModel, FakeTracker, make_balls_table, make_matches

from whyfail.application.leagues import make_leagues
from whyfail.application.match_bugs import BugSettings
from whyfail.application.try_pairs import Pair, describe_pairs, track_pairs, try_pairs
from whyfail.domain.causes import Bug

# 80 more runs came after 10 overs. In 2015 it is 95, so the old model is 15 runs too low.
MATCHES = make_matches({2011: 80, 2012: 80, 2013: 80, 2014: 80, 2015: 95})
SETTINGS = BugSettings(size_step=0.01, largest_size=dict.fromkeys(Bug, 0.5), closest=1.0)
PAIRS = [
    Pair("IPL", changed=2015, normal=2013, bug=Bug.MISSING_BALLS),
    Pair("IPL", changed=2015, normal=2014, bug=Bug.LOST_RUNS),
]


@pytest.fixture
def leagues():
    return make_leagues(MATCHES.innings, MATCHES.balls, AverageRunsModel(), {"IPL": (2011, 2012)})


@pytest.fixture
def table(leagues):
    return try_pairs(leagues, PAIRS, SETTINGS, tolerance=0.01, seed=1)


def test_every_league_has_its_own_old_model():
    """The index shows the matches that a model learned from."""
    model = AverageRunsModel()
    innings = MATCHES.innings.assign(name=lambda table: table["match"]).set_index("name")
    innings.loc[innings["season"] == 2014, "league"] = "BPL"
    seasons = {"IPL": (2011, 2012), "BPL": (2012, 2014)}
    leagues = make_leagues(innings, MATCHES.balls, model, seasons)
    ipl, bpl = model.trained_on
    assert {match[:4] for match in ipl} == {"2011", "2012"}
    assert {match[:4] for match in bpl} == {"2014"}
    assert set(leagues["BPL"].matches.balls["match"]) == set(bpl)
    assert not set(leagues["IPL"].matches.balls["match"]) & set(bpl)


def test_a_season_has_its_own_balls_of_the_first_10_overs():
    balls = make_balls_table(MATCHES.innings["match"].tolist(), overs=20)
    leagues = make_leagues(MATCHES.innings, balls, AverageRunsModel(), {"IPL": (2011, 2012)})
    season = leagues["IPL"].season(2013)
    assert set(season.innings["season"]) == {2013}
    assert set(season.balls["match"]) == set(season.innings["match"])
    assert season.balls["over"].max() == 10
    assert leagues["IPL"].names == {"Reds", "Blues", "Hill"}


def test_the_bug_looks_like_the_real_change(table):
    assert table["real_direction"].tolist() == pytest.approx([-15, -15])
    assert table["normal_direction"].tolist() == pytest.approx([0, 0])
    assert table["bug_direction"].tolist() == pytest.approx([-15, -15], abs=1)
    assert table["size"].between(0.1, 0.5).all()


def test_the_rules_solve_only_the_pair_with_missing_balls(table):
    assert table["real_rules"].tolist() == ["", ""]
    assert table["bug_rules"].tolist() == ["an over without 6 legal balls", ""]
    assert table["rules_right"].tolist() == [True, False]


def test_a_false_alarm_on_the_real_change_is_not_right(leagues):
    """The rules must be right on both sides of the pair."""
    strict = try_pairs(leagues, PAIRS[:1], SETTINGS, tolerance=-1, seed=1)
    assert strict["bug_answer"].tolist() == ["data_broke"]
    assert strict["real_answer"].tolist() == ["data_broke"]
    assert strict["rules_right"].tolist() == [False]


def test_the_text_shows_both_sides(table):
    text = describe_pairs(table)
    assert "1. IPL 2015, real change  |  IPL 2013 with missing_balls (" in text
    assert "direction      -15.0  |  -1" in text
    assert "broken rules   none  |  an over without 6 legal balls" in text
    assert "rules say      game_changed  |  data_broke  ->  solved" in text
    assert "rules say      game_changed  |  game_changed  ->  NOT solved" in text
    assert text.endswith("The fixed rules solve 1 of 2 pairs")


def test_every_pair_becomes_a_run(table):
    tracker = FakeTracker()
    track_pairs(table, SETTINGS, seed=1, tracker=tracker)
    first, second = tracker.runs
    assert (first["name"], second["name"]) == ("IPL 2015 missing_balls", "IPL 2015 lost_runs")
    assert first["settings"]["normal"] == 2013
    assert first["settings"]["seed"] == 1
    assert first["numbers"]["real_direction"] == pytest.approx(-15)
    assert (first["numbers"]["rules_right"], second["numbers"]["rules_right"]) == (1, 0)

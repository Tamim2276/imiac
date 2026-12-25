import pytest
from fakes import make_matches

from whyfail.application.baselines import broken_rules, cause_from_rules
from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug, Cause
from whyfail.domain.innings import Matches

NAMES = {"Reds", "Blues", "Hill"}


@pytest.fixture
def good():
    return make_matches({2020: 80})


def rules(innings, balls, tolerance=0.01):
    return broken_rules(Matches(innings, balls), NAMES, tolerance)


def first_part(table, share=0.05):
    """The rows that get a fault: 5% of the table."""
    return table.index < share * len(table)


def test_good_data_breaks_no_rule(good):
    assert rules(good.innings, good.balls, tolerance=0) == []


@pytest.mark.parametrize(
    ("column", "value", "rule"),
    [
        ("batter", None, "missing values"),
        ("runs", 8, "impossible values"),
        ("runs", -1, "impossible values"),
        ("extras", 7, "impossible values"),  # more extras than runs
        ("over", 21, "impossible values"),
        ("ball", 0, "impossible values"),
        ("legal", False, "an over without 6 legal balls"),
    ],
)
def test_wrong_balls_break_a_rule(good, column, value, rule):
    wrong = good.balls.astype({column: object})
    wrong[column] = wrong[column].where(~first_part(wrong), value)
    assert rule in rules(good.innings, wrong.infer_objects())


def test_repeated_rows_are_found(good):
    twice = good.balls.loc[good.balls.index.repeat(1 + first_part(good.balls))]
    assert "repeated rows" in rules(good.innings, twice.reset_index(drop=True))


def test_too_many_wickets_are_found(good):
    assert rules(good.innings, good.balls.assign(wicket=True)) == ["more than 10 wickets"]


@pytest.mark.parametrize("column", ["batting_team", "bowling_team", "venue"])
def test_unknown_names_are_found(good, column):
    assert rules(good.innings.assign(**{column: "Greens"}), good.balls) == ["unknown names"]


def test_a_few_odd_overs_are_normal(good):
    """Umpires sometimes count wrongly. 1 of 200 overs is below the limit of 1%."""
    odd = good.balls.drop(index=0)
    assert rules(good.innings, odd) == []
    assert rules(good.innings, odd, tolerance=0) == ["an over without 6 legal balls"]


@pytest.mark.parametrize(
    ("bug", "found"),
    [
        (Bug.MISSING_BALLS, ["an over without 6 legal balls"]),
        (Bug.REPEATED_BALLS, ["an over without 6 legal balls"]),
        (Bug.LOST_RUNS, []),
        (Bug.REPEATED_WICKETS, []),
    ],
)
def test_the_rules_see_only_two_of_the_four_bugs(good, bug, found):
    assert rules(good.innings, add_bug(good.balls, bug, size=0.3, seed=1)) == found


def test_a_broken_rule_means_that_the_data_broke():
    assert cause_from_rules(["missing values"]) is Cause.DATA_BROKE
    assert cause_from_rules([]) is Cause.GAME_CHANGED

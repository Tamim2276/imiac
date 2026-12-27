import itertools
import re
from dataclasses import replace

import pandas as pd
import pytest
from fakes import make_case

from whyfail.application.agent_checks import (
    CHECKS,
    CHECKS_OF_DAY_6,
    MAX_ROWS,
    MEASURES_OF_DAY_6,
    Checks,
    measures_in,
)
from whyfail.domain.causes import Bug
from whyfail.domain.measures import CLUES_OF_BUGS, MEANINGS, OF_THE_BALLS, Measure


@pytest.fixture(scope="module")
def checks():
    return Checks(make_case())


def all_calls(offered=CHECKS):
    """Every check with every choice."""
    for check in offered:
        choices = [
            [(name, value) for value in schema.get("enum", ["Match_01"])]
            for name, schema in check.parameters["properties"].items()
        ]
        yield from ((check.name, dict(chosen)) for chosen in itertools.product(*choices))


def rows(text):
    """The table under the title, without the column names."""
    return [line.split(" | ") for line in text.splitlines()[2:]]


@pytest.mark.parametrize(
    ("offered", "number"),
    [(CHECKS, 5 + 8 + 1 + 2 * 13 + 2), (CHECKS_OF_DAY_6, 5 + 8 + 12 + 2 * 12 + 2)],
)
def test_every_choice_gives_a_short_table(checks, offered, number):
    calls = list(all_calls(offered))
    assert len(calls) == number
    for name, arguments in calls:
        lines = checks.run(name, arguments, offered).splitlines()
        assert 3 <= len(lines) <= MAX_ROWS + 3, (name, arguments)
        assert len({line.count("|") for line in lines[1:]}) == 1, (name, arguments)


def test_both_lists_have_the_same_five_checks():
    """They differ only in `compare_periods`: all measures at once, or one at a time."""
    names = [check.name for check in CHECKS]
    assert len(set(names)) == 5
    assert names == [check.name for check in CHECKS_OF_DAY_6]
    assert set(Measure) - set(MEASURES_OF_DAY_6) == {Measure.STAYS_AFTER_WICKET}


def test_no_check_says_what_the_numbers_mean():
    """The agent must notice it. So the results never judge, even if there is a bug."""
    judging = (
        r"suspicious|wrong|bug|fault|missing|broken|should|normal|expected|warning|too (few|many)"
    )
    for bug in Bug:
        broken = Checks(make_case(bug=bug))
        results = [
            broken.run(name, arguments, offered)
            for offered in (CHECKS, CHECKS_OF_DAY_6)
            for name, arguments in all_calls(offered)
        ]
        for text in (*results, *map(str, broken.clues())):
            assert not re.search(judging, text, re.IGNORECASE)
    descriptions = [check.description for check in (*CHECKS, *CHECKS_OF_DAY_6)]
    for text in (*descriptions, *MEANINGS.values()):
        assert not re.search(judging, text, re.IGNORECASE)


def test_all_measures_are_compared_at_once(checks):
    table = {row[0]: row[1:] for row in rows(checks.run("compare_periods", {}))}
    assert list(table) == list(Measure)
    assert table["predicted"] == ["150", "130", "-20", "-20 to -20", "yes"]
    assert table["legal_balls_10"] == ["60", "60", "0", "0 to 0", "no"]


def test_one_measure_is_compared_with_its_spread(checks):
    table = rows(checks.run("compare_periods", {"measure": "predicted"}, CHECKS_OF_DAY_6))
    assert table == [["A", "8", "150", "0", "150", "150"], ["B", "4", "130", "0", "130", "130"]]


@pytest.mark.parametrize("bug", list(Bug))
def test_every_bug_makes_a_clear_difference(checks, bug):
    broken = Checks(make_case(bug=bug, size=0.6))
    before, after = (
        {row[0]: row[1:] for row in rows(one.run("compare_periods", {}))}
        for one in (checks, broken)
    )
    clues = {clue.measure: clue for clue in broken.clues()}
    for measure in CLUES_OF_BUGS[bug]:
        assert before[measure][0] == after[measure][0]  # the bug is only in part B
        assert (before[measure][-1], after[measure][-1]) == ("no", "yes")
        assert str(clues[measure]) == (
            f"{measure}: {after[measure][0]} in A, {after[measure][1]} in B"
        )


def test_only_clear_differences_of_the_recorded_balls_are_clues(checks):
    """The predictions differ, too. But they are not recorded, they come from the model."""
    table = {row[0]: row[-1] for row in rows(checks.run("compare_periods", {}))}
    assert table["predicted"] == "yes"
    expected = [measure for measure in OF_THE_BALLS if table[measure] == "yes"]
    assert [clue.measure for clue in checks.clues()] == expected


def test_we_know_which_measures_a_check_shows(checks):
    assert measures_in("compare_periods", {}) == set(Measure)
    assert measures_in("compare_groups", {"group": "team", "measure": "total"}) == {"total"}
    assert measures_in("compare_periods", {"measure": "total"}) == {"total"}
    assert measures_in("look_at_balls", {"match": "Match_01", "overs": "1-2"}) == set()
    worst = checks.run("worst_matches", {"period": "A"}).splitlines()[1].split(" | ")
    assert measures_in("worst_matches", {"period": "A"}) == set(worst) & set(Measure)


def test_groups_show_both_periods(checks):
    table = rows(checks.run("compare_groups", {"group": "team", "measure": "total"}))
    assert [row[1::2] for row in table] == [["8", "4"]]  # one team bats in all matches


def test_the_balls_of_two_overs(checks):
    case = make_case()
    table = rows(checks.run("look_at_balls", {"match": "Match_09", "overs": "3-4"}))
    real = case.balls[case.balls["match"].eq("Match_09") & case.balls["over"].isin([3, 4])]
    assert [row[:2] for row in table] == real[["over", "ball"]].astype(str).to_numpy().tolist()
    assert [int(row[4]) for row in table] == real["runs"].tolist()
    assert {row[6] for row in table} == {"yes", "no"}


def test_a_column_is_counted_in_both_periods(checks):
    table = rows(checks.run("summarise_column", {"column": "legal"}))
    # Every over has 6 legal balls and one wide.
    assert table == [["no", "80", "14.3%", "40", "14.3%"], ["yes", "480", "85.7%", "240", "85.7%"]]


def test_the_worst_matches_come_first(checks):
    table = rows(checks.run("worst_matches", {"period": "B"}))
    errors = [abs(float(row[-1])) for row in table]
    assert len(errors) == 4
    assert errors == sorted(errors, reverse=True)


@pytest.mark.parametrize(
    ("name", "arguments", "advice"),
    [
        ("find_the_bug", {}, "no function find_the_bug. Use one of: look_at_balls"),
        ("compare_groups", {"group": "team"}, "measure must be one of: total, predicted"),
        ("compare_groups", {"group": "player", "measure": "total"}, "group must be one of: team"),
        ("worst_matches", {"period": "period B"}, "period must be one of: A, B"),
        ("look_at_balls", {"match": "Match_99", "overs": "1-2"}, "from Match_01 to Match_12"),
        ("look_at_balls", {"match": 7, "overs": "1-2"}, "match must be a text"),
    ],
)
def test_a_wrong_call_gets_advice(checks, name, arguments, advice):
    with pytest.raises(ValueError, match=re.escape(advice)):
        checks.run(name, arguments)


def test_a_table_is_cut_after_30_rows():
    case = make_case()
    longer = replace(case, balls=pd.concat([case.balls] * 3))
    text = Checks(longer).run("look_at_balls", {"match": "Match_12", "overs": "1-2"})
    assert len(rows(text)) == MAX_ROWS + 1
    assert text.endswith("(12 more rows are not shown)")  # 3 x 14 balls

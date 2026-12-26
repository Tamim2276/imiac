import re
from dataclasses import replace

import pandas as pd
import pytest
from fakes import make_case

from whyfail.application.agent_checks import CHECK_NAMES, CHECKS, MAX_ROWS, Checks
from whyfail.domain.causes import Bug
from whyfail.domain.measures import CLUES_OF_BUGS, MEANINGS, Measure


@pytest.fixture(scope="module")
def checks():
    return Checks(make_case())


def all_calls():
    """Every check with every choice."""
    for check in CHECKS:
        choices = [
            [(name, value) for value in schema.get("enum", ["Match_01"])]
            for name, schema in check.parameters["properties"].items()
        ]
        for first in choices[0]:
            for others in [[pair] for pair in choices[1]] if len(choices) > 1 else [[]]:
                yield check.name, dict([first, *others])


def rows(text):
    """The table under the title, without the column names."""
    return [line.split(" | ") for line in text.splitlines()[2:]]


def test_there_are_five_checks():
    assert len(CHECK_NAMES) == 5


def test_every_choice_gives_a_short_table(checks):
    calls = list(all_calls())
    assert len(calls) == 5 + 8 + 12 + 24 + 2
    for name, arguments in calls:
        lines = checks.run(name, arguments).splitlines()
        assert 3 <= len(lines) <= MAX_ROWS + 3, (name, arguments)
        assert len({line.count("|") for line in lines[1:]}) == 1, (name, arguments)


def test_no_check_says_what_the_numbers_mean():
    """The agent must notice it. So the results never judge, even if there is a bug."""
    judging = (
        r"suspicious|wrong|bug|fault|missing|broken|should|normal|expected|warning|too (few|many)"
    )
    for bug in Bug:
        broken = Checks(make_case(bug=bug))
        for name, arguments in all_calls():
            assert not re.search(judging, broken.run(name, arguments), re.IGNORECASE)
    for text in (*(check.description for check in CHECKS), *MEANINGS.values()):
        assert not re.search(judging, text, re.IGNORECASE)


def test_both_periods_are_compared(checks):
    table = rows(checks.run("compare_periods", {"measure": "predicted"}))
    assert table == [["A", "8", "150", "0", "150", "150"], ["B", "4", "130", "0", "130", "130"]]


@pytest.mark.parametrize("bug", list(Bug))
def test_every_bug_can_be_found_with_compare_periods(checks, bug):
    broken = Checks(make_case(bug=bug, size=0.6))
    for measure in CLUES_OF_BUGS[bug]:
        (part_a, clean_b), (same_a, broken_b) = (
            rows(one.run("compare_periods", {"measure": measure})) for one in (checks, broken)
        )
        assert part_a == same_a  # the bug is only in part B
        if measure is not Measure.BATTERS:
            assert broken_b != clean_b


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
        ("compare_periods", {}, "measure must be one of: total, predicted"),
        ("compare_periods", {"measure": "runs"}, "measure must be one of"),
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

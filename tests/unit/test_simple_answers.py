"""Answers without an LLM: always retrain, the fixed rules, and the three laws of cricket."""

import pandas as pd
import pytest
from fakes import make_case

from whyfail.application.score_runs import score_runs
from whyfail.application.simple_answers import (
    NO_LLM,
    always_retrain,
    clear_differences,
    cricket_laws,
    fixed_rules,
    simple_records,
)
from whyfail.domain.causes import Action, Bug, Cause, FaultyPart
from whyfail.domain.measures import Measure


def change_game(case, runs):
    """After the same first 10 overs, the totals of part B are higher or lower."""
    in_b = case.innings["period"] == "B"
    innings = case.innings.assign(total=case.innings["total"] + runs * in_b)
    return type(case)(case.case_id, innings, case.balls)


def test_always_retrain_does_not_look_at_the_data():
    answer = always_retrain()
    assert (answer.cause, answer.faulty_part) == (Cause.GAME_CHANGED, FaultyPart.NONE)
    assert answer.action is Action.RETRAIN


@pytest.mark.parametrize("bug", list(Bug))
def test_the_laws_of_cricket_find_every_bug(bug):
    answer = cricket_laws(make_case(bug=bug, size=0.4))
    assert (answer.cause, answer.faulty_part) == (Cause.DATA_BROKE, bug.faulty_part)
    assert answer.action is Action.REPAIR


def test_the_laws_see_both_problems_only_if_the_totals_move():
    broken = make_case(bug=Bug.LOST_RUNS, size=0.4)
    answer = cricket_laws(change_game(broken, 60))
    assert (answer.cause, answer.faulty_part) == (Cause.BOTH, FaultyPart.RUNS)
    assert answer.action is Action.REPAIR_THEN_RETRAIN


def test_with_right_data_a_change_shows_in_the_errors_too():
    case = make_case()
    in_b = case.innings["period"] == "B"
    calm = type(case)(case.case_id, case.innings.assign(predicted=150.0), case.balls)
    assert cricket_laws(calm).cause is Cause.NOT_SURE
    moved = calm.innings.assign(predicted=150.0 - 40 * in_b)
    assert cricket_laws(type(case)(case.case_id, moved, case.balls)).cause is Cause.GAME_CHANGED


def test_the_fixed_rules_see_only_missing_and_repeated_balls():
    """They look at every row and over, as normal data checks do. A quiet bug breaks no rule."""
    found = {bug: fixed_rules(make_case(bug=bug, size=0.4), 0.01) for bug in Bug}
    broken = {bug for bug, answer in found.items() if answer.cause is Cause.DATA_BROKE}
    assert broken == {Bug.MISSING_BALLS, Bug.REPEATED_BALLS}
    assert {found[bug].faulty_part for bug in broken} == {FaultyPart.BALLS}
    assert found[Bug.LOST_RUNS].cause is Cause.GAME_CHANGED
    assert fixed_rules(make_case(), 0.01).action is Action.RETRAIN


def test_a_clean_case_has_no_broken_law():
    clear = clear_differences(make_case())
    laws = {Measure.LEGAL_BALLS, Measure.SWAPS_WITHOUT_RUN, Measure.STAYS_AFTER_WICKET}
    assert not clear & laws


def test_they_are_scored_like_agents():
    records = simple_records([make_case("toy_001", Bug.LOST_RUNS, 0.4)], tolerance=0.01)
    assert [one["agent"] for one in records] == ["always_retrain", "fixed_rules", "cricket_laws"]
    assert {one["llm"] for one in records} == {NO_LLM}
    truth = pd.DataFrame(
        {
            **{"case": ["toy_001"], "cause": ["data_broke"], "faulty_part": ["runs"]},
            **{"season": ["IPL 2020"], "clues": ["runs_10"]},
        }
    )
    scores = score_runs(records, truth).set_index("agent")
    assert scores["right_cause"].to_dict() == {
        **{"always_retrain": False, "fixed_rules": False, "cricket_laws": True},
    }

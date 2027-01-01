"""Stage 2: every new fault breaks only its own part, and the cases follow the old rules."""

import numpy as np
import pandas as pd
import pytest
from fakes import AverageRunsModel, make_matches

from whyfail.application.build_cases import CaseRules, RejectedCaseError, truth_table
from whyfail.application.build_new_faults import (
    NewFaultBuilder,
    NewFaultRules,
    build_new_fault_cases,
    count_new_faults,
)
from whyfail.application.half_seasons import find_half_seasons
from whyfail.application.leagues import make_leagues
from whyfail.domain.causes import Cause, FaultyPart
from whyfail.domain.features import add_averages
from whyfail.domain.innings import BALL_KEY, Matches
from whyfail.domain.new_faults import ErrorType, FaultValues, NewFault, add_new_fault, find_hits

VALUES = FaultValues(scale_by=10, noise=(1, 5))
RUNS, WICKETS = (FaultyPart.RUNS,), (FaultyPart.WICKETS,)
SWAPPED_RUNS = NewFault("swapped_runs", ErrorType.SWAPPED, "runs", RUNS, "extras")
NOISE = NewFault("noisy_runs", ErrorType.NOISE, "runs", RUNS)
SCALED = NewFault("scaled_runs", ErrorType.SCALED, "runs", RUNS)
NO_WICKETS = NewFault("missing_wickets", ErrorType.MISSING, "wicket", WICKETS)
SWAPPED_WICKETS = NewFault(
    "swapped_wickets", ErrorType.SWAPPED, "wicket", (*WICKETS, FaultyPart.BALLS), "legal"
)
WRONG_WICKETS = NewFault("wrong_wickets", ErrorType.OTHER_NAME, "wicket", WICKETS)
OF_THE_BALLS = [SWAPPED_RUNS, NOISE, SCALED, NO_WICKETS, SWAPPED_WICKETS, WRONG_WICKETS]


def name_fault(error, part="venue", swap_with=None):
    return NewFault(f"{error}_{part}", error, part, (FaultyPart.VENUES,), swap_with)


OF_THE_NAMES = [
    *(name_fault(one) for one in (ErrorType.MISSING, ErrorType.OTHER_NAME)),
    name_fault(ErrorType.BROKEN_LETTERS),
    name_fault(ErrorType.SWAPPED, swap_with="batting_team"),
]
by_name = pytest.mark.parametrize("fault", OF_THE_BALLS + OF_THE_NAMES, ids=lambda one: one.name)


@pytest.fixture(scope="module")
def matches():
    made = make_matches({2020: 80}, matches=30)
    teams = [f"Team {number % 4}" for number in range(30)]
    venues = np.where(made.innings.index % 3, "Lower Ground", "Upper Oval")
    return Matches(made.innings.assign(batting_team=teams, venue=venues), made.balls)


def damage(matches, fault, size=0.3, seed=1):
    return add_new_fault(matches, fault, find_hits(matches, fault, size, seed), VALUES, seed)


@by_name
def test_size_0_changes_nothing_and_types_never_change(matches, fault):
    same, broken = damage(matches, fault, size=0), damage(matches, fault, size=0.5)
    pd.testing.assert_frame_equal(same.balls, matches.balls)
    pd.testing.assert_frame_equal(same.innings, matches.innings)
    assert broken.balls.dtypes.equals(matches.balls.dtypes)
    assert broken.innings.dtypes.equals(matches.innings.dtypes)


@by_name
def test_only_the_columns_of_the_fault_change_and_never_the_total(matches, fault):
    broken = damage(matches, fault)
    changed = {
        column
        for old, new in ((matches.balls, broken.balls), (matches.innings, broken.innings))
        for column in old
        if not old[column].equals(new[column])
    }
    assert changed == {fault.part, *([fault.swap_with] if fault.swap_with else [])}
    assert broken.balls[BALL_KEY].equals(matches.balls[BALL_KEY])


@by_name
def test_a_larger_size_hits_the_same_rows_and_more(matches, fault):
    small, large = (find_hits(matches, fault, size, seed=1) for size in (0.2, 0.6))
    assert small.sum() < large.sum()
    assert not (small & ~large).any()


def test_what_each_fault_of_the_balls_does(matches):
    balls = matches.balls
    hit = find_hits(matches, SCALED, 0.3, seed=1)

    def after(fault):
        return damage(matches, fault).balls

    assert after(SCALED)["runs"].equals(balls["runs"].where(~hit, balls["runs"] * 10))
    assert after(SWAPPED_RUNS)["runs"].equals(balls["runs"].where(~hit, balls["extras"]))
    assert after(SWAPPED_RUNS)["extras"].equals(balls["extras"].where(~hit, balls["runs"]))
    assert after(WRONG_WICKETS)["wicket"].equals(balls["wicket"] ^ hit)
    assert after(SWAPPED_WICKETS)["wicket"].equals(balls["wicket"].where(~hit, balls["legal"]))
    assert (after(NOISE)["runs"] - balls["runs"]).abs().mean() > 0.3
    assert damage(matches, NO_WICKETS, size=1).balls["wicket"].sum() == 0


def test_what_each_fault_of_the_names_does(matches):
    old = matches.innings["venue"]
    missing, other, broken, swapped = (
        damage(matches, fault, size=1).innings for fault in OF_THE_NAMES
    )
    assert set(missing["venue"]) == {"unknown"}
    assert (
        other["venue"].map({"Lower Ground": "Upper Oval", "Upper Oval": "Lower Ground"}).equals(old)
    )
    assert set(broken["venue"]) == {"Lớwér Grớúnd", "Úppér Óvál".replace("Ó", "Ớ")}
    assert swapped["batting_team"].equals(old)


# The direction of the old model is -20 in 2015 and 2016, and 0 in all other seasons.
SEASONS = {2011: 80, 2012: 80, 2013: 80, 2014: 80, 2015: 100, 2016: 80}
OLD_MODELS = {"IPL": (2011, 2012)}


@pytest.fixture(scope="module")
def builder():
    made = make_matches(SEASONS, matches=20, luck=10)
    innings = add_averages(made.innings.assign(venue=["Hill", "Lake"] * 60), prior_matches=10)
    leagues = make_leagues(innings, made.balls, AverageRunsModel(), OLD_MODELS)
    halves = find_half_seasons(leagues, OLD_MODELS, normal_limit=6, seed=1)
    largest = {"balls": 0.6, "wickets": 1.0, "matches": 1.0}
    rules = NewFaultRules(2027, 10, (1, 5), 0.02, largest, closest=2.5, cases=5)
    return NewFaultBuilder(
        halves, leagues, AverageRunsModel(), CaseRules(halves_before=2, bug_share=0.5), rules, 10
    )


def test_right_names_have_the_same_averages_and_wrong_names_have_others(builder):
    half = builder.halves["IPL 2014 H2"]
    same = builder._look_up_averages(half.matches, "IPL").innings
    pd.testing.assert_frame_equal(same, half.matches.innings)
    unknown = Matches(half.matches.innings.assign(venue="unknown"), half.matches.balls)
    wrong = builder._look_up_averages(unknown, "IPL").innings
    assert not np.allclose(wrong["venue_average"], same["venue_average"])
    assert wrong["batting_average"].equals(same["batting_average"])


def test_cases_take_turns_and_have_one_right_cause(builder):
    faults = [SWAPPED_RUNS, name_fault(ErrorType.MISSING), NOISE]
    built, rejected = build_new_fault_cases(builder, faults, "more")
    truth = truth_table(built)
    assert truth["case"].tolist() == [f"more_{number:03}" for number in range(1, len(built) + 1)]
    assert 1 <= len(built) <= 5
    assert set(truth["cause"]) == {Cause.DATA_BROKE}
    assert truth["repair_works"].all()
    assert (truth["b_clean_direction"].abs() < 6).all()
    assert "swapped_runs" in set(truth["bug"])

    counts = count_new_faults(faults, truth, rejected).set_index("fault")
    assert counts["cases"].sum() == len(built)
    assert counts.loc["MissingValues_venue", "cases"] == 0
    weak = rejected[rejected["fault"] == "MissingValues_venue"]
    assert len(weak) == 5  # every normal half-season that has one before it
    assert weak["reason"].str.startswith("too weak").all()
    again, _ = build_new_fault_cases(builder, faults, "more")
    assert truth_table(again).equals(truth)
    for one in built:
        real = builder.halves[one.facts["half"]].matches.innings["total"]
        assert one.case.innings["total"].tolist()[-len(real) :] == real.tolist()


def test_a_weak_fault_is_rejected(builder):
    with pytest.raises(RejectedCaseError, match="too weak"):
        builder.find(name_fault(ErrorType.MISSING), builder.halves["IPL 2014 H2"], seed=1)


def test_a_hidden_name_still_looks_broken(builder):
    from whyfail.application.build_new_faults import FoundFault

    half = builder.halves["IPL 2014 H2"]
    shown = {}
    for fault in OF_THE_NAMES:
        last = builder.try_sizes(half, fault, seed=1)[-1]
        innings = builder.build(FoundFault(fault, half, last, "", 0, 1), "more_001").case.innings
        shown[fault.error] = innings[innings["period"] == "B"]
        assert innings.loc[innings["period"] == "A", "venue"].str.startswith("Venue_").all()
    assert set(shown[ErrorType.MISSING]["venue"]) == {"unknown"}
    assert shown[ErrorType.BROKEN_LETTERS]["venue"].str.startswith("Vénúé_").all()
    assert shown[ErrorType.SWAPPED]["venue"].str.startswith("Team_").all()
    assert shown[ErrorType.OTHER_NAME]["venue"].str.startswith("Venue_").all()

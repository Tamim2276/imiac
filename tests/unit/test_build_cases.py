import itertools
from dataclasses import replace

import numpy as np
import pytest
from fakes import AverageRunsModel, make_matches

from whyfail.application.build_cases import (
    CaseBuilder,
    CasePlan,
    CaseRules,
    RejectedCaseError,
    build_cases,
    plan_main_cases,
    truth_table,
)
from whyfail.application.half_seasons import Kind, find_half_seasons
from whyfail.application.leagues import make_leagues
from whyfail.application.match_bugs import BugSettings
from whyfail.domain.causes import Action, Bug, Cause, FaultyPart

# 80 more runs came after 10 overs. In 2015 it is 100. In single matches there is luck.
SEASONS = {2011: 80, 2012: 80, 2013: 80, 2014: 80, 2015: 100, 2016: 80}
OLD_MODELS = {"IPL": (2011, 2012)}
# With only 10 matches, every step of a bug moves the direction by 2 to 4 runs.
GAP = 2.5
BUGS = BugSettings(size_step=0.02, largest_size=dict.fromkeys(Bug, 0.6), closest=GAP)
CHANGE = CasePlan("IPL 2015 H1", Cause.GAME_CHANGED)
BUG = CasePlan("IPL 2014 H2", Cause.DATA_BROKE, Bug.LOST_RUNS)
BOTH = CasePlan("IPL 2015 H2", Cause.BOTH, Bug.REPEATED_BALLS, looks_like="IPL 2014 H1")


@pytest.fixture(scope="module")
def builder():
    matches = make_matches(SEASONS, matches=20, luck=10)
    leagues = make_leagues(matches.innings, matches.balls, AverageRunsModel(), OLD_MODELS)
    halves = find_half_seasons(leagues, OLD_MODELS, normal_limit=6, seed=1)
    return CaseBuilder(
        halves,
        {"IPL": leagues["IPL"].predict},
        AverageRunsModel(),
        BUGS,
        CaseRules(halves_before=2, bug_share=0.5),
    )


@pytest.fixture(scope="module")
def cases(builder):
    plans = plan_main_cases(builder.halves, [BOTH])
    built, rejected = build_cases(plans, builder, "case", seed=1, only_sure=True)
    return built, rejected


def alert_of(case, period):
    """The numbers that an agent sees."""
    innings = case.innings[case.innings["period"] == period]
    return (innings["predicted"] - innings["total"]).mean()


def test_the_plan_has_every_change_and_every_bug_in_every_normal_half(builder):
    plans = plan_main_cases(builder.halves, [BOTH])
    assert [plan.half for plan in plans if plan.cause is Cause.GAME_CHANGED] == [
        "IPL 2015 H1",
        "IPL 2015 H2",
    ]
    broken = [(plan.half, plan.bug) for plan in plans if plan.cause is Cause.DATA_BROKE]
    # The first half-season after the training has no normal matches before it.
    normal = ["IPL 2013 H2", "IPL 2014 H1", "IPL 2014 H2", "IPL 2016 H1", "IPL 2016 H2"]
    assert broken == [(half, bug) for half in normal for bug in Bug]
    assert plans[-1] == BOTH


def test_an_unclear_half_season_is_never_in_the_main_cases(builder):
    unclear = "IPL 2014 H1"
    halves = {**builder.halves, unclear: replace(builder.halves[unclear], kind=Kind.UNCLEAR)}
    plans = plan_main_cases(halves, [])
    assert len(plans) == 2 + 4 * len(Bug)
    assert unclear not in {plan.half for plan in plans}
    after = replace(builder, halves=halves).build(BUG, "case_001", seed=1)
    assert after.facts["a_matches"] == 20  # both halves of 2013


def test_part_a_has_the_last_normal_matches_before_part_b(builder):
    built = builder.build(CHANGE, "case_001", seed=1)
    innings = built.case.innings
    assert innings["period"].tolist() == ["A"] * 20 + ["B"] * 10
    first = ["IPL 2014 H1", "IPL 2014 H2"]
    expected = [total for name in first for total in builder.halves[name].matches.innings["total"]]
    assert innings["total"].tolist()[:20] == expected
    assert alert_of(built.case, "A") == pytest.approx(0, abs=0.1)
    assert alert_of(built.case, "B") == pytest.approx(-20, abs=0.1)


def test_a_change_has_clean_data_and_no_faulty_part(builder):
    truth = builder.build(CHANGE, "case_001", seed=1).truth
    assert (truth.cause, truth.faulty_part) == (Cause.GAME_CHANGED, FaultyPart.NONE)
    assert truth.right_action is Action.RETRAIN
    assert truth.season == "IPL 2015"
    assert truth.clues == ("total",)


def test_a_bug_copies_a_real_change(builder):
    built = builder.build(BUG, "case_001", seed=1)
    assert built.truth.faulty_part is FaultyPart.RUNS
    assert built.truth.season == "IPL 2014"
    assert built.truth.clues == ("swaps_without_run_10",)
    assert built.facts["looks_like"] in {"IPL 2015 H1", "IPL 2015 H2"}
    assert alert_of(built.case, "B") == pytest.approx(-20, abs=GAP + 0.1)
    assert built.facts["b_clean_direction"] == pytest.approx(0)


def test_a_toy_change_moves_only_the_runs_after_over_10(builder):
    plain = builder.build(CasePlan(BUG.half, Cause.GAME_CHANGED), "toy_001", seed=1)
    toy = builder.build(CasePlan(BUG.half, Cause.GAME_CHANGED, late_runs=1.5), "toy_001", seed=1)
    in_b = plain.case.innings["period"] == "B"
    later = plain.case.innings["total"] - plain.case.innings["runs_10"]
    moved = toy.case.innings["total"] - plain.case.innings["total"]
    assert moved[~in_b].eq(0).all()
    assert (moved - 0.5 * later)[in_b].abs().max() <= 0.5  # rounded to whole runs
    assert toy.case.balls.equals(plain.case.balls)
    assert toy.facts["b_clean_direction"] == toy.facts["b_direction"] == pytest.approx(-40, abs=0.1)
    assert (plain.facts["late_runs"], toy.facts["late_runs"]) == (1.0, 1.5)


def test_a_toy_bug_has_the_size_of_the_plan(builder):
    plan = CasePlan(BUG.half, Cause.BOTH, Bug.MISSING_BALLS, size=0.4, late_runs=1.5)
    built = builder.build(plan, "toy_001", seed=1)
    assert (built.facts["size"], built.facts["looks_like"]) == (0.4, "")
    assert built.facts["b_clean_direction"] == pytest.approx(-40, abs=0.1)
    legal = built.case.balls.groupby("match")["legal"].sum()
    period = built.case.innings.set_index("match")["period"]
    assert legal[period == "A"].eq(60).all()
    assert legal[period == "B"].mean() == pytest.approx(0.6 * 60, abs=4)


def test_the_real_totals_are_never_broken(builder):
    built = builder.build(BUG, "case_001", seed=1)
    real = builder.halves[BUG.half].matches.innings["total"]
    assert built.case.innings["total"].tolist()[-10:] == real.tolist()


def test_two_problems_can_hide_each_other(builder):
    built = builder.build(BOTH, "case_001", seed=1)
    assert alert_of(built.case, "B") == pytest.approx(0, abs=GAP + 0.1)
    assert built.facts["b_clean_direction"] == pytest.approx(-20)
    assert built.truth.clues == ("legal_balls_10", "total")
    assert built.truth.right_action is Action.REPAIR_THEN_RETRAIN


def test_a_change_that_no_bug_can_copy_is_rejected(builder):
    """Repeated balls make the prediction too high, but the real changes are too low."""
    with pytest.raises(RejectedCaseError, match="cannot copy any real change"):
        builder.build(CasePlan(BUG.half, Cause.DATA_BROKE, Bug.REPEATED_BALLS), "x", seed=1)


def test_the_bug_must_cause_enough_of_the_alert(builder):
    strict = replace(builder, rules=CaseRules(halves_before=2, bug_share=1.5))
    with pytest.raises(RejectedCaseError, match="too little of the alert"):
        strict.build(BUG, "x", seed=1)


def test_every_case_is_built_or_rejected_with_a_reason(builder, cases):
    built, rejected = cases
    assert len(built) + len(rejected) == len(plan_main_cases(builder.halves, [BOTH]))
    assert set(rejected["bug"]) == {"repeated_balls", "repeated_wickets"}
    assert rejected["reason"].str.contains("cannot copy").all()


def test_the_right_action_works_in_every_case(cases):
    table = truth_table(cases[0])
    for row in table.to_dict("records"):
        assert row[f"{row['right_action']}_works"], row["half"]
    assert not table.loc[table["cause"] == "data_broke", "retrain_works"].any()


def test_a_case_is_rejected_if_the_right_action_does_not_work(builder):
    class Useless(AverageRunsModel):
        def train(self, inputs, totals):
            return lambda matches: np.zeros(len(matches))

    useless = replace(builder, new_model=Useless())
    built, rejected = build_cases([CHANGE], useless, "case", seed=1, only_sure=True)
    assert built == []
    assert rejected["reason"].tolist() == ["retrain does not work"]
    built, rejected = build_cases([CHANGE], useless, "practice", seed=1, only_sure=False)
    assert [one.case.case_id for one in built] == ["practice_001"]


def test_the_number_of_a_case_says_nothing(cases):
    built, _ = cases
    ids = [one.case.case_id for one in built]
    assert ids == [f"case_{number:03}" for number in range(1, len(built) + 1)]
    causes = [one.truth.cause for one in built]
    changes_of_cause = sum(one != other for one, other in itertools.pairwise(causes))
    assert changes_of_cause > len(set(causes)) - 1  # so the causes are mixed


def test_every_case_has_its_own_codes(builder):
    """Otherwise Player_007 would be the same person in two cases."""
    built, _ = build_cases([CHANGE, CHANGE], builder, "case", seed=1, only_sure=True)
    first, second = (one.case.balls for one in built)
    assert first["runs"].equals(second["runs"])
    assert not first["batter"].equals(second["batter"])


def test_the_same_seed_builds_the_same_cases(builder):
    plans = [CHANGE, BUG]
    first, second = (build_cases(plans, builder, "case", 5, only_sure=True)[0] for _ in range(2))
    for one, other in zip(first, second, strict=True):
        assert one.truth == other.truth
        assert one.case.innings.equals(other.case.innings)
        assert one.case.balls.equals(other.case.balls)


def test_the_alert_of_the_case_is_the_alert_in_the_facts(builder):
    """What the agent sees and what we analyse must be the same."""
    built = builder.build(BUG, "case_001", seed=1)
    assert alert_of(built.case, "B") == pytest.approx(built.facts["b_direction"], abs=0.06)
    assert alert_of(built.case, "A") == pytest.approx(built.facts["a_direction"], abs=0.06)

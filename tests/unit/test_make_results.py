"""Made-up runs of six cases, so that every number can be counted by hand."""

import pandas as pd
import pytest
from fakes import FakeTracker

from whyfail.application.make_results import (
    Comparison,
    ResultSettings,
    RunSet,
    case_groups,
    make_results,
    track_results,
)

CASES = [f"case_00{number}" for number in range(1, 7)]
TRUTH = pd.DataFrame(
    {
        "case": CASES,
        "cause": ["data_broke"] * 4 + ["game_changed", "both"],
        "faulty_part": ["runs"] * 4 + ["none", "runs"],
        "season": "IPL 2019",
        "clues": "total",
        "half": [f"half {number}" for number in range(6)],
        "b_direction": [-9.0, -8.0, 9.0, -7.0, -10.0, 1.0],
        "retrain_works": [False] * 4 + [True, False],
        "repair_works": [True] * 4 + [False, False],
        "repair_then_retrain_works": [False] * 5 + [True],
    }
)
ACTIONS = {"data_broke": "repair", "game_changed": "retrain", "both": "repair_then_retrain"}
RIGHT = TRUTH["cause"].tolist()
TRAPPED = ["game_changed"] * 2 + RIGHT[2:]  # the first two bugs are called a real change


def runs(causes, llm="large", agent="normal", label="hidden", **changes):
    """One run for each case, in the same order."""
    calls = [{"number": 1, "function": "compare_periods", "arguments": {"measure": "total"}}]
    costs = dict.fromkeys(("replies", "input_tokens", "output_tokens", "seconds"), 1)
    return [
        {
            **{"case": case, "llm": llm, "agent": agent, "label": label, "setup": "abc"},
            **{"season_shown": None, "calls": calls, "season_guess": None, "error": "", **costs},
            "answer": cause
            and {
                **{"cause": cause, "faulty_part": "none" if cause == "game_changed" else "runs"},
                **{"action": ACTIONS[cause], "evidence": [1]},
            },
            **changes,
        }
        for case, cause in zip(CASES, causes, strict=True)
    ]


def settings(*comparisons):
    if not comparisons:
        one = Comparison(
            "wrong against hidden",
            RunSet("normal", ("hidden",)),
            RunSet("normal", ("famous_wrong", "quiet_wrong")),
            above=-10,
        )
        comparisons = (one,)
    return ResultSettings(1, 500, ("half 0",), tuple(comparisons))


def pick(table, **values):
    """The only row with these values."""
    for name, value in values.items():
        table = table[table[name] == value]
    assert len(table) == 1, table
    return table.iloc[0]


@pytest.fixture
def records():
    """A famous season traps the large LLM in 2 cases. Nothing else changes."""
    return [
        *runs(RIGHT),
        *runs(TRAPPED, label="famous_wrong"),
        *runs(RIGHT, label="quiet_wrong"),
    ]


@pytest.fixture
def results(records):
    return make_results(records, [], TRUTH, settings())


def test_the_main_table_shows_every_true_cause(results):
    row = pick(results["right_answers"], label="famous_wrong")
    assert (row["runs"], row["right_cause"], row["right_cause_percent"]) == (6, 4, 66.7)
    assert (row["data_broke_right"], row["data_broke_runs"]) == (2, 4)
    assert (row["game_changed_right"], row["both_right"]) == (1, 1)
    assert row["fix_works"] == 4
    trap = pick(results["answers"], label="famous_wrong", truth="data_broke", answer="game_changed")
    assert trap["runs"] == 2


def test_a_harmful_label_has_a_positive_effect(results):
    row = pick(
        results["label_effect"], label="famous_wrong", cases="all cases", outcome="right_cause"
    )
    assert (row["right_hidden"], row["right_label"]) == (6, 4)
    assert (row["right_to_wrong"], row["wrong_to_right"], row["other_cause"]) == (2, 0, 2)
    assert row["effect"] == 33.3
    assert row["low"] <= row["effect"] <= row["high"]
    assert row["p_value"] == 0.5
    quiet = pick(
        results["label_effect"], label="quiet_wrong", cases="all cases", outcome="right_cause"
    )
    assert (quiet["effect"], quiet["other_cause"]) == (0, 0)


def test_the_effect_is_also_shown_for_groups_of_cases(results):
    effects = results["label_effect"].query("label == 'famous_wrong' and outcome == 'right_cause'")
    shown = effects.set_index("cases")
    assert shown["runs"].to_dict() == {
        "all cases": 6,
        "data broke": 4,
        "game changed": 1,
        "both": 1,
        "data broke, predictions too low": 3,
        "data broke, predictions too high": 1,
        "without moved totals": 5,
    }
    assert shown.loc["data broke, predictions too high", "effect"] == 0
    assert shown.loc["data broke, predictions too low", "effect"] == 66.7
    assert pd.isna(shown.loc["both", "low"])  # one half-season gives no interval


def test_only_bug_cases_leave_the_group_when_the_totals_moved():
    groups = case_groups(TRUTH, ["half 0", "half 4"])
    assert groups["without moved totals"] == set(CASES[1:])


def test_one_hidden_run_is_compared_with_two_labels(results):
    row = pick(results["comparisons"], outcome="right_cause")
    assert (row["pairs"], row["right_before"], row["right_after"]) == (12, 12, 10)
    assert row["change"] == -16.7
    assert pd.isna(row["p_value"])  # every case is there twice
    assert (row["prediction"], row["agrees"]) == ("above -10", "False")
    assert len(results["predictions"]) == 1


def test_the_two_llms_are_compared_case_by_case(records):
    small = [
        run
        for label in ("hidden", "famous_wrong", "quiet_wrong")
        for run in runs(RIGHT, llm="small", label=label)
    ]
    comparisons = make_results([*records, *small], [], TRUTH, settings())["comparisons"]
    own = comparisons[comparisons["outcome"] == "right_cause"].set_index("llm")
    assert own["change"].to_dict() == {"large": -16.7, "small": 0, "large minus small": -16.7}
    assert own.loc["small", "agrees"] == "True"
    assert own.loc["large minus small", "prediction"] == ""


def test_an_agent_without_a_hidden_run_starts_from_the_normal_one(records):
    blind = runs(RIGHT, agent="blind_first", label="famous_wrong")
    effects = make_results([*records, *blind], [], TRUTH, settings())["label_effect"]
    row = pick(effects, agent="blind_first", cases="all cases", outcome="right_cause")
    assert (row["hidden_answer_of"], row["right_hidden"], row["effect"]) == ("normal", 6, 0)


def test_a_second_run_shows_luck_and_never_changes_the_main_numbers(records):
    results = make_results([*records, *runs(TRAPPED)], [], TRUTH, settings())
    luck = pick(
        results["label_effect"], label="hidden_again", cases="all cases", outcome="right_cause"
    )
    assert (luck["effect"], luck["other_cause"]) == (33.3, 2)
    assert pick(results["right_answers"], label="hidden")["right_cause"] == 6
    assert results["rounds"].empty  # that needs three runs


def test_three_rounds_give_an_average(records):
    results = make_results(
        [*records, *runs(RIGHT), *runs(RIGHT)]
        + [*runs(TRAPPED, label="famous_wrong"), *runs(RIGHT, label="famous_wrong")]
        + runs(RIGHT, label="quiet_wrong")[:3],
        [],
        TRUTH,
        settings(),
    )
    rounds = results["rounds"].set_index("label")
    assert list(rounds.index) == ["hidden", "famous_wrong"]  # the quiet one is not complete
    famous = rounds.loc["famous_wrong"]
    assert famous[[f"right_round_{n}" for n in (1, 2, 3)]].tolist() == [4, 4, 6]
    assert famous["average_percent"] == 77.8  # 14 of 18
    assert famous["effect"] == 22.2


def test_why_an_answer_was_wrong():
    look = {"number": 1, "function": "compare_periods", "arguments": {"measure": "runs_10"}}
    answers = [
        *runs(TRAPPED),
        *runs(TRAPPED, label="true", calls=[look]),
        *runs([None, *RIGHT[1:]], label="famous_wrong"),
    ]
    wrong = make_results(answers, [], TRUTH, settings())["wrong_answers"].set_index("label")
    assert wrong["wrong"].to_dict() == {"hidden": 2, "true": 2, "famous_wrong": 1}
    assert wrong.loc["hidden", "named_but_wrong"] == 2
    assert wrong.loc["true", "did_not_look"] == 2
    assert wrong.loc["famous_wrong", "no_answer"] == 1


def test_season_guesses_count_only_hidden_runs(records):
    records[0] = {**records[0], "season_guess": "IPL 2019"}
    records[6] = {**records[6], "season_guess": "IPL 2019"}  # there, a season was shown
    row = make_results(records, [], TRUTH, settings())["season_guesses"].iloc[0]
    assert (row["season_guessed"], row["right_cause_if_guessed"]) == (1, 1)
    assert row["right_cause_if_not"] == 5


def test_answers_without_an_llm_can_be_compared_with_every_llm(records):
    rules = runs(TRAPPED, llm="no LLM", agent="fixed_rules")
    better = Comparison("x", RunSet("fixed_rules", ("hidden",)), RunSet("normal", ("hidden",)))
    results = make_results(records, rules, TRUTH, settings(better))
    row = pick(results["comparisons"], outcome="right_cause")
    assert (row["llm"], row["change"], row["p_value"]) == ("large", 33.3, 0.5)
    assert "fixed_rules" in set(results["right_answers"]["agent"])
    assert "fixed_rules" not in set(results["wrong_answers"]["agent"])


def test_failed_runs_do_not_count(records):
    failed = runs([None] * 6, error="no reply")
    row = pick(make_results([*failed, *records], [], TRUTH, settings())["costs"], agent="normal")
    assert (row["runs"], row["failed"]) == (18, 0)


@pytest.mark.parametrize(
    ("limits", "change", "agrees"),
    [
        ({"above": -10}, -9.9, True),
        ({"above": -10}, -10, False),
        ({"below": 0}, 0, False),
        ({"at_least": 10}, 9.9999999999, True),
        ({"at_least": 10}, 9.9, False),
    ],
)
def test_a_prediction_has_a_clear_limit(limits, change, agrees):
    one = Comparison("x", RunSet("normal", ("hidden",)), RunSet("split", ("hidden",)), **limits)
    assert one.agrees_with(change) is agrees


def test_the_labels_of_a_comparison_must_fit_together():
    with pytest.raises(ValueError, match="needs 1 label, or as many"):
        Comparison("x", RunSet("normal", ("hidden", "true")), RunSet("split", ("hidden",)))


def test_the_comparisons_are_saved_for_each_llm(results):
    tracker = FakeTracker()
    track_results(results, "main", tracker)
    (run,) = tracker.runs
    assert (run["experiment"], run["name"]) == ("results", "main large")
    assert run["settings"]["01"] == "wrong against hidden"
    assert run["numbers"]["01 change"] == -16.7

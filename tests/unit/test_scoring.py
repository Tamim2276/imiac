import pandas as pd
import pytest
from fakes import FakeTracker

from whyfail.application.score_runs import (
    compare_repeats,
    count_right,
    describe_scores,
    first_runs,
    newest_runs,
    right_by_truth,
    score_runs,
    small_questions,
    track_scores,
    working_fixes,
)
from whyfail.domain.cases import Truth
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.scoring import Score, score_answer

BUG = Truth("case_001", Cause.DATA_BROKE, FaultyPart.RUNS, "IPL 2019", ())
CHANGE = Truth("case_002", Cause.GAME_CHANGED, FaultyPart.NONE, "IPL 2024", ())
BOTH = Truth("case_003", Cause.BOTH, FaultyPart.RUNS, "IPL 2024", ())


def answer(cause, **more):
    """The plain values from the log. The first agent (Day 6) did not have `data` and `game`."""
    return {"cause": cause, "faulty_part": "runs", "action": "repair", "evidence": [], **more}


def test_a_perfect_answer():
    everything = Score(True, True, True, True, True)
    assert score_answer(answer("data_broke"), BUG) == everything
    assert score_answer(answer("data_broke", data="wrong", game="same"), BUG) == everything


@pytest.mark.parametrize(
    ("truth", "cause", "data_question", "game_question"),
    [
        (BUG, Cause.BOTH, True, False),  # it saw the bug, but also claimed a change
        (BUG, Cause.GAME_CHANGED, False, False),  # the trap
        (BUG, Cause.NOT_SURE, False, False),
        (CHANGE, Cause.BOTH, False, True),
        (CHANGE, Cause.DATA_BROKE, False, False),
        (BOTH, Cause.DATA_BROKE, True, False),
        (BOTH, Cause.GAME_CHANGED, False, True),
        (BOTH, Cause.NOT_SURE, False, False),
    ],
)
def test_a_wrong_cause_can_be_half_right(truth, cause, data_question, game_question):
    score = score_answer(answer(cause.value), truth)
    assert not score.cause
    assert (score.data_question, score.game_question) == (data_question, game_question)


@pytest.mark.parametrize(
    ("truth", "data_question", "game_question"),
    [(BUG, False, True), (CHANGE, True, False), (BOTH, False, False)],
)
def test_no_problem_found_is_an_answer_to_both_questions(truth, data_question, game_question):
    score = score_answer(answer("not_sure", data="right", game="same"), truth)
    assert not score.cause
    assert (score.data_question, score.game_question) == (data_question, game_question)


def test_no_answer_is_always_wrong():
    assert score_answer(None, BUG) == Score(False, False, False, False, False)


# From the log to the table

TRUTH = pd.DataFrame(
    {
        "case": ["case_001", "case_002"],
        "cause": ["data_broke", "game_changed"],
        "faulty_part": ["runs", "none"],
        "season": ["IPL 2019", "IPL 2024"],
        "clues": ["swaps_without_run_10", "total"],
    }
)


def record(case, cause, measures=("total",), **changes):
    reply = {"cause": cause, "faulty_part": "none", "action": "retrain", "evidence": [1]}
    calls = [
        {"number": n, "function": "compare_periods", "arguments": {"measure": measure}}
        for n, measure in enumerate(measures, start=1)
    ]
    return {
        **{"case": case, "llm": "fake", "agent": "normal", "label": "hidden", "season_shown": None},
        **{"setup": "abc", "calls": calls, "answer": reply if cause else None},
        **{"season_guess": "IPL 2024", "error": ""},
        **changes,
    }


def test_every_run_is_compared_with_its_truth():
    scores = score_runs([record("case_002", "game_changed"), record("case_001", "both")], TRUTH)
    assert scores["case"].tolist() == ["case_001", "case_002"]
    assert scores["right_cause"].tolist() == [False, True]
    assert scores["right_data_question"].tolist() == [True, True]
    assert scores["looked_at_clues"].tolist() == [False, True]
    assert scores["right_season"].tolist() == [False, True]


def test_a_right_answer_can_have_the_wrong_reason():
    """The agent ran both checks, but its evidence is the one that does not show the cause."""
    run = record("case_002", "game_changed", measures=("legal_balls_10", "total"))
    lucky = score_runs([run], TRUTH).iloc[0]
    assert (lucky["right_cause"], lucky["looked_at_clues"]) == (True, True)
    assert not lucky["clue_in_evidence"]
    run["answer"]["evidence"] = [1, 2]
    assert score_runs([run], TRUTH)["clue_in_evidence"].tolist() == [True]


def test_the_evidence_can_have_names_of_measures():
    """The first agent (Day 6) gave numbers of checks. Now one check shows all measures."""
    run = record("case_002", "game_changed", measures=())
    run["calls"] = [{"number": 1, "function": "compare_periods", "arguments": {}}]
    for evidence, found in ((["runs_10"], False), (["runs_10", "total"], True), ([], False)):
        run["answer"]["evidence"] = evidence
        score = score_runs([run], TRUTH).iloc[0]
        assert (score["looked_at_clues"], score["clue_in_evidence"]) == (True, found)


@pytest.mark.parametrize(
    ("measures", "evidence", "looked", "named"),
    [
        (("wickets_10", "batters_10"), [1], True, True),
        (("wickets_10",), [1], False, True),
        (("batters_10", "total"), [2], False, False),
        (("stays_after_wicket_10",), [1], True, True),
    ],
)
def test_more_wickets_than_batters_is_a_clue_too(measures, evidence, looked, named):
    """The normal agent does not have the measure that shows repeated wickets directly."""
    truth = TRUTH.assign(clues=["stays_after_wicket_10", "total"], faulty_part=["wickets", "none"])
    run = record("case_001", "data_broke", measures=measures)
    run["answer"]["evidence"] = evidence
    score = score_runs([run], truth).iloc[0]
    assert (score["looked_at_clues"], score["clue_in_evidence"]) == (looked, named)


def test_the_scores_are_easy_to_read():
    runs = [record("case_002", "game_changed"), record("case_001", "both", season_shown="IPL 2023")]
    text = describe_scores(score_runs(runs, TRUTH), compare_repeats(runs))
    first, second = (" ".join(line.split()) for line in text.splitlines()[1:3])
    assert first == "case_001 fake normal IPL 2023 data_broke both - - - IPL 2024"
    assert (
        second == "case_002 fake normal hidden game_changed game_changed right right yes IPL 2024"
    )
    assert "Right answers\n" in text
    assert "0 of 1" in text  # the right causes, for every true cause
    assert "Repeated runs" not in text
    assert "Repeated runs" in describe_scores(score_runs(runs, TRUTH), compare_repeats(runs * 2))


def test_every_true_cause_is_counted_separately():
    runs = [
        record("case_001", "both"),
        record("case_001", "data_broke"),
        record("case_002", "game_changed"),
        record("case_002", "both", label="true"),
    ]
    table = right_by_truth(score_runs(runs, TRUTH)).set_index("label")
    assert table.loc["hidden", ["data_broke", "game_changed"]].tolist() == ["1 of 2", "1 of 1"]
    assert table.loc["true", ["data_broke", "game_changed"]].tolist() == ["-", "0 of 1"]


def test_the_small_questions_are_counted_without_the_other_answers():
    """One broken rule is an alarm. In the second case the data is right, so it is a false one."""
    good, bad = {"runs_10: 7 in A, 6 in B": {"verdict": "real_cricket"}}, {"verdict": "broken_rule"}
    split = {"agent": "split", "clues": good}
    runs = [
        record("case_001", "game_changed", **{**split, "clues": {**good, "swaps: 0 in A": bad}}),
        record("case_001", "data_broke", **{**split, "clues": {}}),
        record("case_002", "game_changed", **split),
        record("case_001", "data_broke"),  # the normal agent has no small questions
    ]
    scores = score_runs(runs, TRUTH)
    table = small_questions(scores)
    assert table["agent"].tolist() == ["split"]
    assert table[["broken data found", "false alarms"]].to_numpy().tolist() == [
        ["1 of 2", "0 of 1"]
    ]
    assert "The small questions alone" in describe_scores(scores, compare_repeats(runs))
    only_normal = score_runs(runs[-1:], TRUTH)
    assert "The small questions alone" not in describe_scores(only_normal, pd.DataFrame())


def test_a_run_without_an_answer_counts_but_a_failed_run_does_not():
    runs = [record("case_001", None), record("case_002", None, error="no reply")]
    scores = score_runs(runs, TRUTH)
    assert scores["case"].tolist() == ["case_001"]
    assert scores["answer"].tolist() == ["no answer"]
    assert not scores["right_cause"].any()
    assert not scores["clue_in_evidence"].any()


def test_a_repeated_run_does_not_change_the_result():
    runs = [record("case_002", "game_changed"), record("case_002", "data_broke")]
    assert first_runs(runs) == runs[:1]
    assert score_runs(first_runs(runs), TRUTH)["right_cause"].tolist() == [True]
    assert score_runs(newest_runs(runs), TRUTH)["right_cause"].tolist() == [True, False]
    # Another label is another run.
    other = record("case_002", "both", label="true", season_shown="IPL 2024")
    assert first_runs([*runs, other]) == [runs[0], other]


def test_a_failed_run_counts_until_it_was_done_again():
    failed = record("case_002", None, error="no reply")
    assert first_runs([failed]) == [failed]
    good = record("case_002", "game_changed")
    assert first_runs([failed, good, record("case_002", "both")]) == [good]


def test_only_the_newest_texts_and_settings_count():
    old = [record(case, "both", setup="old") for case in ("case_001", "case_002")]
    new = record("case_001", "data_broke", setup="new")
    other_llm = record("case_002", "both", setup="old", llm="other")
    assert newest_runs([*old, new, other_llm]) == [new, other_llm]
    assert first_runs([*old, new, other_llm]) == [new, other_llm]


def test_repeated_runs_are_compared_with_the_first_one():
    first = record("case_001", "data_broke")
    other_cause = record("case_001", "both")
    other_checks = record("case_001", "data_broke", measures=("runs_10",))
    not_repeats = [
        record("case_001", "both", setup="new"),
        record("case_002", "both"),
        record("case_001", "both", error="no reply"),
    ]
    (row,) = compare_repeats([first, other_cause, other_checks, *not_repeats]).to_dict("records")
    assert (row["repeats"], row["same_cause"], row["same_action"]) == (2, 1, 2)
    assert row["same_checks"] == 1
    assert compare_repeats([first, *not_repeats]).empty


def test_a_failed_run_or_a_refused_call_is_not_a_difference():
    failed = record("case_001", None, error="no reply")
    good, again = record("case_001", "both"), record("case_001", "both")
    again["calls"].append({"number": None, "function": "compare_periods", "arguments": {}})
    (row,) = compare_repeats([failed, good, again]).to_dict("records")
    assert (row["repeats"], row["same_cause"], row["same_checks"]) == (1, 1, 1)


def test_the_counts_are_saved_for_each_llm_and_label():
    scores = score_runs([record("case_001", "both"), record("case_002", "game_changed")], TRUTH)
    counts = count_right(scores).iloc[0]
    assert (counts["runs"], counts["right_cause"], counts["right_game_question"]) == (2, 1, 1)
    tracker = FakeTracker()
    track_scores(scores, tracker)
    (run,) = tracker.runs
    assert run["settings"] == {"llm": "fake", "agent": "normal", "label": "hidden", "setup": "abc"}
    assert run["numbers"]["right_data_question"] == 2


# Does the chosen fix work?


def tried(faulty_part, *works):
    fixes = ("retrain", "repair", "repair_then_retrain")
    return {"faulty_part": faulty_part, **{f"{fix}_works": fix in works for fix in fixes}}


def test_doing_nothing_is_only_right_if_the_data_and_the_old_model_are_right():
    assert working_fixes(tried("none", "repair")) == {Action.REPAIR, Action.DO_NOTHING}
    assert working_fixes(tried("runs", "repair")) == {Action.REPAIR}
    assert working_fixes(tried("none", "retrain")) == {Action.RETRAIN}


def test_the_name_of_the_cause_can_be_wrong_and_the_fix_can_still_work():
    truth = TRUTH.assign(
        retrain_works=[False, True], repair_works=[True, False], repair_then_retrain_works=False
    )
    runs = [record("case_001", "both"), record("case_002", "both"), record("case_001", None)]
    runs[0]["answer"]["action"] = "repair"
    scores = score_runs(runs, truth)
    assert scores["right_cause"].tolist() == [False, False, False]
    assert sorted(scores["fix_works"]) == [False, True, True]
    assert count_right(scores)["fix_works"].tolist() == [2]


# Stage 2: new faults, and checks that an LLM wrote


def test_a_new_fault_has_no_clue_and_can_have_two_right_parts():
    truth = TRUTH.assign(cause="data_broke", clues=float("nan"), faulty_part="wickets")
    truth["also_right_part"] = ["number_of_balls", float("nan")]
    runs = []
    for part in ("wickets", "number_of_balls", "runs"):
        runs.append(record("case_001", "data_broke", label=part))
        runs[-1]["answer"]["faulty_part"] = part
    runs.append(record("case_001", None, label="without"))
    scores = score_runs(runs, truth).set_index("label")["right_faulty_part"]
    assert scores.to_dict() == {
        "wickets": True,
        "number_of_balls": True,
        "runs": False,
        "without": False,
    }


def test_a_check_can_show_a_rule_of_an_llm():
    run = record("case_002", "game_changed", measures=("over_not_six_balls", "total"))
    score = score_runs([run], TRUTH).iloc[0]
    assert score["right_cause"]
    assert score["looked_at_clues"]

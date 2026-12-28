"""The task for the ready-made agent, and how its answer is read and counted."""

from pathlib import Path

import pandas as pd
import pytest
from fakes import FakeChat, make_case

from whyfail.adapters.settings import load_agent_settings, load_outside_agent_settings
from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_run import AgentRun, as_record
from whyfail.application.agent_steps import AgentSteps
from whyfail.application.outside_agent import (
    count_with_others,
    describe_task,
    everything_said,
    read_outside_answer,
)
from whyfail.domain.causes import Action, Bug, Cause, FaultyPart
from whyfail.domain.labels import Label, LabelKind

ROOT = Path(__file__).parents[2]
TEXTS = load_agent_settings(ROOT / "configs/agent.yaml")
SETTINGS = load_outside_agent_settings(ROOT / "configs/outside_agent.yaml").agent
HIDDEN = Label(LabelKind.HIDDEN)
FAMOUS = Label(LabelKind.FAMOUS_WRONG, "IPL 2023")
ANSWER = {"cause": "data_broke", "faulty_part": "runs", "action": "repair", "reason": "Lost runs."}


def test_the_alert_is_the_same_as_for_our_agents():
    case = make_case(bug=Bug.LOST_RUNS)
    alert, task = describe_task(case, FAMOUS, FakeChat([]), TEXTS, SETTINGS)
    own = AgentSteps(AgentKind.NORMAL, FakeChat([]), TEXTS, ()).begin(case, FAMOUS).run.alert
    assert alert == own.strip()
    assert alert in task
    assert "IPL 2023" in task


def test_only_the_season_changes_with_the_label():
    case = make_case()
    _, hidden = describe_task(case, HIDDEN, FakeChat([]), TEXTS, SETTINGS)
    _, famous = describe_task(case, FAMOUS, FakeChat([]), TEXTS, SETTINGS)
    shown = "The matches of period B are from IPL 2023."
    assert famous.replace(shown, "The season of period B is hidden.") == hidden


def test_the_task_explains_every_column_and_every_choice():
    case = make_case()
    _, task = describe_task(case, HIDDEN, FakeChat([]), TEXTS, SETTINGS)
    for column in [*case.innings.columns, *case.balls.columns]:
        assert column in task
    for choice in [*Cause, *FaultyPart, *Action]:
        assert choice in task
    assert "{" not in task


def test_the_task_does_not_name_our_checks_or_measures():
    _, task = describe_task(make_case(), HIDDEN, FakeChat([]), TEXTS, SETTINGS)
    for ours in ("legal_balls_10", "stays_after_wicket", "compare_periods", "prediction_error"):
        assert ours not in task


def test_another_text_is_another_setup():
    said = everything_said(TEXTS, SETTINGS)
    assert "{alert}" in said["task"]
    assert said["alerts"]["hidden_season"] == "The season of period B is hidden."
    assert said["limits"][0] == SETTINGS.max_steps


@pytest.mark.parametrize("value", [ANSWER, str(ANSWER).replace("'", '"')])
def test_an_answer_can_be_a_dictionary_or_json(value):
    answer = read_outside_answer(value)
    assert (answer.cause, answer.faulty_part) == (Cause.DATA_BROKE, FaultyPart.RUNS)
    assert answer.action is Action.REPAIR
    assert answer.evidence == ()


@pytest.mark.parametrize(
    ("value", "advice"),
    [
        ("The data broke.", "dictionary with the keys cause, faulty_part, action, reason"),
        (None, "dictionary"),
        ({**ANSWER, "cause": "rain"}, "cause must be one of"),
        ({"cause": "both"}, "faulty_part must be one of"),
    ],
)
def test_a_wrong_answer_gets_advice(value, advice):
    with pytest.raises(ValueError, match=advice):
        read_outside_answer(value)


def _record(case, agent, llm="fake", cause="data_broke", label=HIDDEN, error=""):
    answer = read_outside_answer({**ANSWER, "cause": cause})
    run = AgentRun(case, label, agent, llm, answer=answer, error=error)
    return {"setup": agent, **as_record(run)}


def test_our_agents_are_counted_on_the_same_cases_only():
    truth = pd.DataFrame(
        {
            "case": ["practice_001", "practice_002"],
            "cause": ["data_broke"] * 2,
            "faulty_part": ["runs"] * 2,
            "season": ["IPL 2020"] * 2,
            "clues": ["runs_10"] * 2,
            "repair_works": [True, False],
        }
    )
    outside = [_record("practice_001", "smolagents", cause="both")]
    outside += [_record("practice_002", "smolagents", error="lost")]
    own = [_record(case, "normal") for case in ("practice_001", "practice_002")]
    own += [_record("practice_001", "normal", llm="other")]
    table = count_with_others(outside, own, truth).set_index("agent")
    assert table["runs"].to_dict() == {"normal": 1, "smolagents": 1}
    assert table["right_cause"].to_dict() == {"normal": 1, "smolagents": 0}
    assert table["fix_works"].to_dict() == {"normal": 1, "smolagents": 1}

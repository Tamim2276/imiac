import pytest

from whyfail.domain.causes import Action, Cause, DataState, FaultyPart, GameState, find_cause
from whyfail.domain.diagnosis import (
    ActionReport,
    DataReport,
    Diagnosis,
    DirectAnswer,
    GameReport,
    join_reports,
    read_answer,
)
from whyfail.domain.measures import Measure

GOOD_ANSWER = {
    "reason": "Some balls are missing.",
    "data": "wrong",
    "faulty_part": "number_of_balls",
    "game": "ends_higher",
    "action": "repair_then_retrain",
    "evidence": ["legal_balls_10", "total"],
}


def test_every_form_is_read_from_a_function_call():
    reason, evidence = GOOD_ANSWER["reason"], (Measure.LEGAL_BALLS, Measure.TOTAL)
    data, part, game = DataState.WRONG, FaultyPart.BALLS, GameState.ENDS_HIGHER
    assert read_answer(DataReport, GOOD_ANSWER) == DataReport(reason, data, part, evidence)
    assert read_answer(GameReport, GOOD_ANSWER) == GameReport(reason, game, evidence)
    action = Action.REPAIR_THEN_RETRAIN
    assert read_answer(ActionReport, GOOD_ANSWER) == ActionReport(reason, action)
    full = Diagnosis(reason, data, part, game, action, evidence)
    assert read_answer(Diagnosis, GOOD_ANSWER) == full
    assert full.cause is Cause.BOTH


def test_the_normal_agent_names_the_cause_itself():
    """Its evidence are the numbers of its checks. Gemini sends every number with a point."""
    answer = {**GOOD_ANSWER, "cause": "both", "evidence": [1, 3.0]}
    assert read_answer(DirectAnswer, answer) == DirectAnswer(
        *(GOOD_ANSWER["reason"], Cause.BOTH, FaultyPart.BALLS, Action.REPAIR_THEN_RETRAIN),
        evidence=(1, 3),
    )


@pytest.mark.parametrize(
    ("name", "value", "advice"),
    [
        ("cause", "the weather", "cause must be one of: game_changed, data_broke"),
        ("evidence", "check 1", "evidence must be a list of check numbers"),
        ("evidence", [1.5], "evidence must contain whole numbers only"),
        ("evidence", ["total"], "evidence must contain whole numbers only"),
        ("evidence", [True], "evidence must contain whole numbers only"),
    ],
)
def test_wrong_answers_of_the_normal_agent_are_refused_too(name, value, advice):
    answer = {**GOOD_ANSWER, "cause": "both", "evidence": [1], name: value}
    with pytest.raises(ValueError, match=advice):
        read_answer(DirectAnswer, answer)


def test_small_reports_become_one_final_answer():
    data = DataReport("Balls are lost.", DataState.WRONG, FaultyPart.BALLS, (Measure.LEGAL_BALLS,))
    game = GameReport("", GameState.SAME, (Measure.TOTAL, Measure.LEGAL_BALLS))
    joined = join_reports(data, game, ActionReport("Load it again.", Action.REPAIR))
    assert joined == Diagnosis(
        "Balls are lost. Load it again.",
        *(DataState.WRONG, FaultyPart.BALLS, GameState.SAME, Action.REPAIR),
        evidence=(Measure.LEGAL_BALLS, Measure.TOTAL),
    )
    assert joined.cause is Cause.DATA_BROKE


@pytest.mark.parametrize(
    ("name", "value", "advice"),
    [
        ("data", "broken", "data must be one of: right, wrong. Got: 'broken'"),
        ("data", None, "data must be one of"),
        ("faulty_part", "Venue_07", "faulty_part must be one of"),
        ("faulty_part", "balls", "faulty_part must be one of: number_of_balls"),
        ("faulty_part", "none", "choose a faulty_part if the data is wrong"),
        ("game", "changed", "game must be one of: same, ends_higher, ends_lower"),
        ("action", "repair the data", "action must be one of"),
        ("evidence", "total", "evidence must be a list of measures"),
        ("evidence", None, "evidence must be a list of measures"),
        ("evidence", [2], "evidence must be names of measures. Got: 2"),
        ("evidence", ["total", "speed"], "evidence must be names of measures. Got: 'speed'"),
        ("evidence", list(Measure)[:4], "evidence can have at most 3 measures"),
    ],
)
def test_wrong_answers_are_refused_with_advice(name, value, advice):
    with pytest.raises(ValueError, match=advice):
        read_answer(Diagnosis, {**GOOD_ANSWER, name: value})


def test_right_data_has_no_faulty_part():
    with pytest.raises(ValueError, match="none if it is right"):
        read_answer(DataReport, {**GOOD_ANSWER, "data": "right"})


def test_small_things_are_forgiven():
    """An LLM sometimes forgets the reason, or names the same measure twice."""
    answer = {**GOOD_ANSWER, "reason": None, "evidence": ["total", "total"], "idea": "?"}
    assert read_answer(GameReport, answer) == GameReport(
        "", GameState.ENDS_HIGHER, (Measure.TOTAL,)
    )


@pytest.mark.parametrize(
    ("data", "game", "cause"),
    [
        ("right", "same", "not_sure"),
        ("right", "ends_lower", "game_changed"),
        ("wrong", "same", "data_broke"),
        ("wrong", "ends_higher", "both"),
    ],
)
def test_the_two_answers_together_are_the_cause(data, game, cause):
    assert find_cause(DataState(data), GameState(game)) == cause

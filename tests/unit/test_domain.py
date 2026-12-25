import pytest

from whyfail.domain.cases import Truth
from whyfail.domain.causes import Action, Bug, Cause, FaultyPart
from whyfail.domain.diagnosis import Diagnosis
from whyfail.domain.labels import Label, LabelKind

GOOD_ANSWER = {
    "cause": "data_broke",
    "faulty_part": "balls",
    "action": "repair",
    "evidence": [2, 5.0],
}


def test_answer_is_read_from_a_function_call():
    assert Diagnosis.from_arguments(GOOD_ANSWER) == Diagnosis(
        Cause.DATA_BROKE, FaultyPart.BALLS, Action.REPAIR, (2, 5)
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("cause", "bad luck"),
        ("cause", None),
        ("faulty_part", "Venue_07"),
        ("action", "repair the data"),
        ("evidence", "check 2"),
        ("evidence", [1.5]),
        ("evidence", [True]),
        ("evidence", None),
    ],
)
def test_wrong_answers_are_refused_with_a_clear_message(name, value):
    with pytest.raises(ValueError, match=name):
        Diagnosis.from_arguments({**GOOD_ANSWER, name: value})


@pytest.mark.parametrize(
    ("cause", "part", "action"),
    [
        (Cause.GAME_CHANGED, FaultyPart.NONE, Action.RETRAIN),
        (Cause.DATA_BROKE, FaultyPart.VENUES, Action.REPAIR),
        (Cause.BOTH, FaultyPart.TEAMS, Action.REPAIR_THEN_RETRAIN),
    ],
)
def test_each_cause_has_one_right_action(cause, part, action):
    assert Truth("case_001", cause, part, "IPL 2023", ()).right_action is action


@pytest.mark.parametrize(
    ("cause", "part"),
    [
        (Cause.GAME_CHANGED, FaultyPart.BALLS),
        (Cause.DATA_BROKE, FaultyPart.NONE),
        (Cause.NOT_SURE, FaultyPart.NONE),
    ],
)
def test_impossible_truths_are_refused(cause, part):
    with pytest.raises(ValueError):
        Truth("case_001", cause, part, "IPL 2023", ())


def test_every_bug_breaks_a_known_part():
    assert {bug.faulty_part for bug in Bug} == set(FaultyPart) - {FaultyPart.NONE}


def test_labels():
    assert Label(LabelKind.HIDDEN).season is None
    assert Label(LabelKind.TRUE, "IPL 2023").season == "IPL 2023"
    with pytest.raises(ValueError):
        Label(LabelKind.HIDDEN, "IPL 2023")
    with pytest.raises(ValueError):
        Label(LabelKind.FAMOUS_WRONG)
    with pytest.raises(ValueError):
        Label(LabelKind.HIDDEN, fact="A new rule started.")

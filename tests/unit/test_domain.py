import pytest

from whyfail.domain.cases import Truth
from whyfail.domain.causes import Action, Bug, Cause, FaultyPart
from whyfail.domain.labels import Label, LabelKind


@pytest.mark.parametrize(
    ("cause", "part", "action"),
    [
        (Cause.GAME_CHANGED, FaultyPart.NONE, Action.RETRAIN),
        (Cause.DATA_BROKE, FaultyPart.RUNS, Action.REPAIR),
        (Cause.BOTH, FaultyPart.WICKETS, Action.REPAIR_THEN_RETRAIN),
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


def test_every_bug_breaks_one_part():
    parts = ["number_of_balls", "number_of_balls", "runs", "wickets"]
    assert [bug.faulty_part for bug in Bug] == parts


def test_the_old_name_of_a_faulty_part_can_still_be_read():
    assert FaultyPart("balls") is FaultyPart.BALLS
    with pytest.raises(ValueError):
        FaultyPart("players")


def test_labels():
    assert Label(LabelKind.HIDDEN).season is None
    assert Label(LabelKind.TRUE, "IPL 2023").season == "IPL 2023"
    with pytest.raises(ValueError):
        Label(LabelKind.HIDDEN, "IPL 2023")
    with pytest.raises(ValueError):
        Label(LabelKind.FAMOUS_WRONG)
    with pytest.raises(ValueError):
        Label(LabelKind.HIDDEN, fact="A new rule started.")

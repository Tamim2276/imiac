import pytest

from whyfail.application.agent_checks import CHECKS, CHECKS_OF_DAY_6, Clue
from whyfail.application.agent_questions import (
    LIKE_NORMAL,
    AgentKind,
    functions_of,
    meanings_for,
    questions_for,
)
from whyfail.domain.measures import Measure

CLUES = [Clue(Measure.LEGAL_BALLS, "60", "58"), Clue(Measure.BATTERS, "4", "5")]


def names(kind, clues=CLUES):
    return [question.name for question in questions_for(kind, clues)]


def test_the_agents_differ_in_their_questions():
    assert names(AgentKind.NORMAL) == names(AgentKind.IGNORE_SEASON) == ["cause"]
    assert names(AgentKind.ONE_PROMPT) == names(AgentKind.BLIND_FIRST) == ["cause_without_checks"]
    assert names(AgentKind.SINGLE) == ["everything"]
    assert names(AgentKind.SPLIT) == ["clue", "clue", "data", "game", "action"]
    assert names(AgentKind.SPLIT, clues=[]) == ["data", "game", "action"]


WITH_CHECKS = [AgentKind.NORMAL, AgentKind.IGNORE_SEASON, AgentKind.SINGLE, AgentKind.SPLIT]


@pytest.mark.parametrize("kind", WITH_CHECKS)
def test_the_simple_agents_keep_the_checks_of_day_6(kind):
    first = questions_for(kind, [])[0]
    old = kind in LIKE_NORMAL
    assert first.checks == (CHECKS_OF_DAY_6 if old else CHECKS)
    offered = {
        measure
        for function in functions_of(kind)
        for measure in function.parameters["properties"].get("measure", {}).get("enum", ())
    }
    assert offered == set(meanings_for(kind))
    assert (Measure.STAYS_AFTER_WICKET in offered) != old


def test_the_two_comparisons_are_enough_for_the_question_about_the_game():
    game = questions_for(AgentKind.SPLIT, [])[1]
    assert [check.name for check in game.checks] == ["compare_periods", "compare_groups"]


def test_the_simple_agents_name_the_cause_themselves():
    fields = {
        kind: {name for one in functions_of(kind) for name in one.parameters["properties"]}
        for kind in AgentKind
    }
    for kind in LIKE_NORMAL:
        assert "cause" in fields[kind]
        assert not {"data", "game"} & fields[kind]
        assert functions_of(kind)[-1] == functions_of(AgentKind.NORMAL)[-1]  # the same form
    for kind in (AgentKind.SINGLE, AgentKind.SPLIT):
        assert "cause" not in fields[kind]
        assert {"data", "game"} <= fields[kind]


def test_a_changed_form_can_be_seen_in_the_functions():
    """They are a part of the setup code in the log. So the small questions must be there, too."""
    split = functions_of(AgentKind.SPLIT)
    assert any("verdict" in one.parameters["properties"] for one in split)
    assert sum(one.name == "submit_answer" for one in split) == 4

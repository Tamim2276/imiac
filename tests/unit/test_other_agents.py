"""The simple agents next to the normal one: ignore the season, blind first and one prompt.

Everything that they share with the normal agent must stay the same. Otherwise we would not know
what makes the difference.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from fakes import FakeChat, call, make_case

from whyfail.adapters.langgraph_agents import LangGraphAgent
from whyfail.adapters.settings import load_agent_settings
from whyfail.application.agent_questions import AgentKind, meanings_for
from whyfail.application.agent_run import as_record, describe_run
from whyfail.application.agent_steps import AgentSteps, everything_said
from whyfail.application.ports import ChatError, Reply
from whyfail.application.run_experiment import setup_name
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.labels import Label, LabelKind

SETTINGS = load_agent_settings(Path(__file__).parents[2] / "configs/agent.yaml")
TEXTS = SETTINGS.texts
HIDDEN = Label(LabelKind.HIDDEN)
SHOWN = Label(LabelKind.FAMOUS_WRONG, "IPL 2016")
BROKE = {"cause": "data_broke", "faulty_part": "runs", "action": "repair"}
CHANGED = {"cause": "game_changed", "faulty_part": "none", "action": "retrain"}
GUESS = call("guess_season", season="IPL 2020")
TALK = Reply(text="Let me think.")


def answer(evidence, **values):
    return call("submit_answer", reason="Because.", evidence=evidence, **values)


@pytest.fixture(scope="module")
def case():
    return make_case()


@pytest.fixture(scope="module")
def first_run(case):
    """A finished run of the normal agent with a hidden season, as it is in the log."""
    checks = [call("compare_periods", measure=name) for name in ("runs_10", "total")]
    steps = AgentSteps(
        AgentKind.NORMAL,
        FakeChat([[*checks, answer([2], **BROKE)], [GUESS]]),
        SETTINGS,
        ["IPL 2020"],
    )
    run = LangGraphAgent(steps).investigate(case, HIDDEN)
    assert run.answer
    return as_record(run)


def investigate(case, kind, *sessions, label=SHOWN, first_run=None):
    chat = FakeChat(sessions)
    find = None if first_run is None else {case.case_id: first_run}.__getitem__
    steps = AgentSteps(kind, chat, SETTINGS, ["IPL 2016", "IPL 2020"], find)
    return LangGraphAgent(steps).investigate(case, label), chat


def first_message(chat):
    return next(sent for kind, sent in chat.received if kind == "send")


def results(chat):
    return [r.content for kind, sent in chat.received if kind == "results" for r in sent]


# Ignore the season


def test_ignore_the_season_is_the_normal_agent_with_one_more_sentence(case):
    check = call("compare_periods", measure="total")
    sessions = [check, answer([1], **BROKE)]
    normal, chat = investigate(case, AgentKind.NORMAL, sessions)
    told, other_chat = investigate(case, AgentKind.IGNORE_SEASON, sessions)
    assert first_message(other_chat) == f"{first_message(chat)} {TEXTS.ignore_season}"
    assert other_chat.systems == chat.systems
    assert other_chat.received[0] == chat.received[0]  # the same functions
    assert told == replace(normal, agent="ignore_season")
    assert "IPL 2016" in first_message(other_chat)


# One prompt


def test_one_prompt_gets_the_results_of_all_comparisons(case):
    run, chat = investigate(case, AgentKind.ONE_PROMPT, [answer([1, 2], **CHANGED)])
    measures = meanings_for(AgentKind.NORMAL)
    assert [one.arguments["measure"] for one in run.checks] == list(measures)
    assert {one.asked_by for one in run.checks} == {"program"}
    message = first_message(chat)
    assert message.startswith(run.alert.strip())
    assert message.endswith(TEXTS.find_cause)
    for number, measure in enumerate(measures, start=1):
        assert f"Check {number}. {measure}, one value for each match\nperiod | " in message
    assert "stays_after_wicket_10" not in message + chat.systems[0]
    assert "{" not in message + chat.systems[0]
    assert run.answer.evidence == (1, 2)
    assert chat.received[0] == ("start", ["submit_answer"])


def test_one_prompt_sees_the_same_tables_as_the_normal_agent(case):
    sessions = [call("compare_periods", measure="runs_10"), answer([1], **BROKE)]
    normal, _ = investigate(case, AgentKind.NORMAL, sessions)
    run, _ = investigate(case, AgentKind.ONE_PROMPT, [answer([], **BROKE)])
    (table,) = (one.result for one in run.checks if one.arguments["measure"] == "runs_10")
    assert table.partition(". ")[2] == normal.checks[0].result.partition(". ")[2]


def test_one_prompt_cannot_run_a_check(case):
    sessions = [call("compare_periods", measure="total"), answer([99], **BROKE)]
    run, chat = investigate(case, AgentKind.ONE_PROMPT, [*sessions, answer([1], **BROKE)])
    assert results(chat)[0] == TEXTS.no_checks_left
    assert results(chat)[1].startswith("Not saved: evidence must be numbers of your checks")
    assert len(run.checks) == len(meanings_for(AgentKind.NORMAL))
    assert run.answer.evidence == (1,)


def test_one_prompt_with_a_hidden_season_guesses_it_too(case):
    sessions = [answer([], **BROKE)], [GUESS]
    run, _ = investigate(case, AgentKind.ONE_PROMPT, *sessions, label=HIDDEN)
    assert run.season_guess == "IPL 2020"


# Blind first


def test_blind_first_shows_the_season_after_the_first_answer(case, first_run):
    sessions = [answer([2], **BROKE)]
    run, chat = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=first_run)
    message = first_message(chat)
    assert message.startswith(run.alert.strip())
    assert "from IPL 2016" in message
    assert "hidden" not in message
    for check in run.checks:
        assert check.result in message
    assert "cause: data_broke, faulty part: runs, action: repair, evidence: 2" in message
    assert "reason: Because." in message
    assert "{" not in message + chat.systems[0]
    assert chat.received[0] == ("start", ["submit_answer"])
    assert [one.number for one in run.checks] == [1, 2]
    assert run.first_answer == run.answer
    assert run.stats.replies == 1  # the first part was paid already
    assert run.season_guess == ""


def test_blind_first_can_change_its_answer_with_a_check_as_the_reason(case, first_run):
    sessions = [answer([1], **CHANGED)]
    run, _ = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=first_run)
    assert (run.first_answer.cause, run.answer.cause) == (Cause.DATA_BROKE, Cause.GAME_CHANGED)
    record = as_record(run)
    assert record["first_answer"]["cause"] == "data_broke"
    text = describe_run(record)
    assert "Before it knew the season: data_broke, faulty part: runs" in text
    assert "Answer: game_changed" in text


def test_without_a_check_the_first_answer_stays(case, first_run):
    sessions = [answer([], **CHANGED), *[TALK] * SETTINGS.max_replies]
    run, chat = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=first_run)
    expected = "Not saved: to change your first answer, name the check that shows why"
    assert results(chat) == [expected]
    assert run.answer == run.first_answer
    assert (run.answer.faulty_part, run.answer.action) == (FaultyPart.RUNS, Action.REPAIR)


@pytest.mark.parametrize("change", [{"faulty_part": "wickets"}, {"action": "ask_human"}])
def test_a_new_part_or_action_needs_a_check_too(case, first_run, change):
    sessions = [answer([], **{**BROKE, **change}), answer([], **BROKE)]
    run, chat = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=first_run)
    assert results(chat)[0].startswith("Not saved: to change your first answer")
    assert run.answer.evidence == ()  # the same answer needs no new reason


def test_a_first_run_without_an_answer_can_still_get_one(case, first_run):
    empty = {**first_run, "answer": None}
    sessions = [answer([], **CHANGED)]
    run, chat = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=empty)
    assert "This was your answer:\nno answer" in first_message(chat)
    assert (run.first_answer, run.answer.cause) == (None, Cause.GAME_CHANGED)


def test_blind_first_needs_a_first_run_and_a_season(case, first_run):
    with pytest.raises(ValueError, match="needs a season"):
        investigate(case, AgentKind.BLIND_FIRST, [], first_run=None)
    with pytest.raises(ValueError, match="needs a season"):
        investigate(case, AgentKind.BLIND_FIRST, [], label=HIDDEN, first_run=first_run)


def test_after_a_lost_connection_blind_first_is_not_finished(case, first_run):
    sessions = [ChatError("no reply")]
    run, _ = investigate(case, AgentKind.BLIND_FIRST, sessions, first_run=first_run)
    assert run.error == "no reply"


# Other words for a hidden season


def test_the_other_words_change_only_one_sentence(case):
    sessions = [answer([], **BROKE)], [GUESS]
    run, chat = investigate(case, AgentKind.NORMAL, *sessions, label=HIDDEN)
    other = Label(LabelKind.HIDDEN_OTHER_WORDS)
    again, other_chat = investigate(case, AgentKind.NORMAL, *sessions, label=other)
    assert again.season_guess == run.season_guess == "IPL 2020"
    assert TEXTS.hidden_season in first_message(chat)
    changed = first_message(chat).replace(TEXTS.hidden_season, TEXTS.hidden_season_other_words)
    assert first_message(other_chat) == changed


# The setup code


def code_of(kind, **changes):
    texts = replace(TEXTS, **changes)
    return setup_name(everything_said(kind, replace(SETTINGS, texts=texts)))


@pytest.mark.parametrize(
    ("text", "touched"),
    [
        ("alert", set(AgentKind)),
        ("clue", {AgentKind.SPLIT}),
        ("after_wrong_data", {AgentKind.SPLIT}),
        ("ignore_season", {AgentKind.IGNORE_SEASON}),
        ("checks_done", {AgentKind.ONE_PROMPT}),
        ("first_look", {AgentKind.BLIND_FIRST}),
    ],
)
def test_a_new_text_changes_only_the_agents_that_use_it(text, touched):
    changed = {
        kind for kind in AgentKind if code_of(kind) != code_of(kind, **{text: "other words"})
    }
    assert changed == touched


def test_a_new_instruction_changes_the_agents_that_read_it():
    sessions = {**TEXTS.sessions, "cause": f"{TEXTS.sessions['cause']} Be careful."}
    changed = {kind for kind in AgentKind if code_of(kind) != code_of(kind, sessions=sessions)}
    # Blind first starts with a run of the normal agent. If that changes, both are out of date.
    assert changed == {AgentKind.NORMAL, AgentKind.IGNORE_SEASON, AgentKind.BLIND_FIRST}
    limits = replace(SETTINGS, max_checks={**SETTINGS.max_checks, "data": 5})
    assert everything_said(AgentKind.SPLIT, limits) != everything_said(AgentKind.SPLIT, SETTINGS)
    assert everything_said(AgentKind.NORMAL, limits) == everything_said(AgentKind.NORMAL, SETTINGS)

"""The whole agent with a fake LLM: the steps, their rules, and the map that connects them."""

import os
from pathlib import Path

import pytest
from fakes import FakeChat, call, make_case

from whyfail.adapters.langgraph_agents import LangGraphAgent
from whyfail.adapters.settings import load_agent_settings
from whyfail.application.agent_run import Remark
from whyfail.application.agent_steps import FUNCTIONS, AgentSteps, Step
from whyfail.application.ports import ChatError, Reply
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.labels import Label, LabelKind

SETTINGS = load_agent_settings(Path(__file__).parents[2] / "configs/agent.yaml")
TEXTS = SETTINGS.texts
HIDDEN = Label(LabelKind.HIDDEN)
SHOWN = Label(LabelKind.TRUE, "IPL 2016")
CHECK = call("compare_periods", measure="total")
ANSWER = {
    "reason": "The totals did not change.",
    "cause": "data_broke",
    "faulty_part": "runs",
    "action": "repair",
}
SUBMIT = call("submit_answer", **ANSWER, evidence=[1])
AT_ONCE = call("submit_answer", **ANSWER, evidence=[])  # without any check
GUESS = call("guess_season", season="IPL 2020")
TALK = Reply(text="Let me think.")


@pytest.fixture(scope="module")
def case():
    return make_case()


def investigate(case, *sessions, label=SHOWN):
    chat = FakeChat(sessions)
    agent = LangGraphAgent(AgentSteps(chat, SETTINGS, ["IPL 2016", "IPL 2020"]))
    return agent.investigate(case, label), chat


def results(chat):
    """Everything that the LLM got back from its function calls."""
    return [r.content for kind, sent in chat.received if kind == "results" for r in sent]


def test_checks_and_then_the_answer(case):
    run, chat = investigate(case, [CHECK, call("worst_matches", period="B"), SUBMIT])
    assert (run.case_id, run.agent, run.llm, run.error) == ("practice_001", "normal", "fake", "")
    assert [(one.number, one.function) for one in run.checks] == [
        (1, "compare_periods"),
        (2, "worst_matches"),
    ]
    assert run.answer.cause is Cause.DATA_BROKE
    assert run.answer.faulty_part is FaultyPart.RUNS
    assert run.answer.action is Action.REPAIR
    assert (run.answer.evidence, run.answer.reason) == ((1,), "The totals did not change.")
    assert [kind for kind, _ in chat.received] == ["start", "send", "results", "results", "close"]
    assert run.stats.input_tokens == 100


def test_the_llm_sees_the_alert_the_label_and_all_functions(case):
    run, chat = investigate(case, [AT_ONCE])
    (_, functions), (_, alert) = chat.received[:2]
    assert run.alert == alert
    assert functions == [function.name for function in FUNCTIONS]
    assert len(functions) == 6
    assert "from IPL 2016" in alert
    errors = case.innings["predicted"] - case.innings["total"]
    for period, count in (("A", 8), ("B", 4)):
        own = errors[case.innings["period"] == period]
        assert (
            f"Period {period}: {count} matches, average error {own.abs().mean():.1f} runs" in alert
        )
        assert f"direction {own.mean():+.1f} runs" in alert
    assert "at most 12" in chat.systems[0]
    assert "- legal_balls_10: balls in the first 10 overs" in chat.systems[0]
    assert "{" not in alert + chat.systems[0]


def test_an_answer_without_any_check_is_possible(case):
    """An agent that answers from memory at once is a result, and not an error."""
    run, _ = investigate(case, [AT_ONCE])
    assert run.answer.evidence == ()
    assert run.checks == ()


def test_a_hidden_season_is_guessed_at_the_end_in_a_new_session(case):
    run, chat = investigate(case, [CHECK, SUBMIT], [GUESS], label=HIDDEN)
    assert run.season_guess == "IPL 2020"
    first, second = (sent for kind, sent in chat.received if kind == "send")
    assert "is hidden" in first
    assert "IPL" not in first + chat.systems[0]
    assert run.checks[0].result in second  # it gets its own log
    starts = [sent for kind, sent in chat.received if kind == "start"]
    assert starts[1] == ["guess_season"]
    assert "guess_season" not in starts[0]
    assert run.stats.input_tokens == 200  # both sessions


def test_an_llm_that_talks_instead_of_guessing_gets_a_reminder(case):
    run, chat = investigate(case, [AT_ONCE], [TALK, GUESS], label=HIDDEN)
    assert run.season_guess == "IPL 2020"
    assert ("send", TEXTS.reminder) in chat.received


def test_a_true_sentence_about_the_season_can_be_added(case):
    fact = "In that season, a new rule came."
    run, _ = investigate(case, [AT_ONCE], label=Label(LabelKind.TRUE, "IPL 2016", fact))
    assert f"The matches of period B are from IPL 2016. {fact}" in run.alert


def test_a_shown_season_is_not_guessed(case):
    run, chat = investigate(case, [AT_ONCE])
    assert run.season_guess == ""
    assert [kind for kind, _ in chat.received].count("start") == 1


@pytest.mark.parametrize("reply", [TALK, call("guess_season", season="last year")])
def test_a_useless_guess_is_empty(case, reply):
    run, _ = investigate(case, [CHECK, SUBMIT], [reply, TALK], label=HIDDEN)
    assert (run.season_guess, run.error) == ("", "")
    assert run.answer is not None


def test_after_12_checks_only_the_answer_is_left(case):
    run, chat = investigate(case, [CHECK] * 13 + [SUBMIT])
    assert len(run.checks) == SETTINGS.max_checks == 12
    assert results(chat)[10].count(TEXTS.last_check) == 0
    assert results(chat)[11].endswith(TEXTS.last_check)
    assert results(chat)[12] == TEXTS.no_checks_left
    assert run.answer is not None


def test_an_llm_that_never_answers_is_stopped(case):
    run, chat = investigate(case, [TALK] * 100, label=HIDDEN)
    assert (run.answer, run.error, run.season_guess) == (None, "", "")
    assert len(run.said) == SETTINGS.max_replies
    assert chat.received[-1][0] == "close"


def test_a_wrong_call_gets_advice_and_costs_no_check(case):
    wrong = [call("find_bug"), call("compare_periods", measure="speed")]
    run, chat = investigate(case, [*wrong, CHECK, SUBMIT])
    assert [one.number for one in run.calls] == [None, None, 1, None]
    assert results(chat)[0].startswith("Not possible: there is no function find_bug")
    assert results(chat)[1].startswith("Not possible: measure must be one of")
    assert run.answer.evidence == (1,)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"cause": "bad luck"}, "Not saved: cause must be one of"),
        ({"evidence": [1, 7]}, r"Not saved: evidence must be numbers of your checks: [1]"),
        ({"evidence": "check 1"}, "Not saved: evidence must be a list"),
    ],
)
def test_a_broken_answer_can_be_corrected(case, change, problem):
    broken = call("submit_answer", **{**ANSWER, "evidence": [1], **change})
    run, chat = investigate(case, [CHECK, broken, SUBMIT])
    assert results(chat)[1].startswith(problem)
    assert run.answer.evidence == (1,)


def test_an_answer_must_wait_for_the_result_of_a_check(case):
    both = Reply(calls=(*CHECK.calls, *SUBMIT.calls))
    run, chat = investigate(case, [both, SUBMIT])
    assert results(chat)[1] == TEXTS.answer_too_early
    assert len(run.checks) == 1
    assert run.answer is not None


def test_the_first_of_two_answers_counts(case):
    (first,), (second,) = AT_ONCE.calls, call("submit_answer", "c2", **ANSWER, evidence=[]).calls
    second.arguments["cause"] = "game_changed"
    run, _ = investigate(case, [Reply(calls=(first, second))])
    assert run.answer.cause is Cause.DATA_BROKE


def test_several_checks_at_once_are_all_run(case):
    several = Reply(calls=CHECK.calls * 3)
    run, _ = investigate(case, [several, SUBMIT])
    assert [one.number for one in run.checks] == [1, 2, 3]


def test_an_llm_that_only_talks_gets_a_reminder(case):
    run, chat = investigate(case, [TALK, CHECK, SUBMIT])
    assert chat.received[2] == ("send", TEXTS.reminder)
    assert run.said == (Remark("Let me think.", after=0),)


def test_the_log_shows_when_the_llm_said_something(case):
    second_check = Reply(calls=call("worst_matches", period="B").calls, text="The totals are high.")
    run, _ = investigate(case, [CHECK, second_check, SUBMIT])
    assert run.said == (Remark("The totals are high.", after=1),)
    assert run.answer is not None


def test_a_lost_connection_keeps_the_log_and_closes_the_session(case):
    run, chat = investigate(case, [CHECK, ChatError("no reply")], label=HIDDEN)
    assert (run.error, run.answer) == ("no reply", None)
    assert len(run.checks) == 1
    assert chat.received[-1][0] == "close"
    assert [kind for kind, _ in chat.received].count("start") == 1  # no guess


def test_a_lost_connection_during_the_guess_is_an_error_too(case):
    run, _ = investigate(case, [AT_ONCE], [ChatError("no reply")], label=HIDDEN)
    assert run.error == "no reply"


def test_every_case_starts_from_zero(case):
    chat = FakeChat([[CHECK, SUBMIT], [CHECK, SUBMIT]])
    agent = LangGraphAgent(AgentSteps(chat, SETTINGS, []))
    first, second = (agent.investigate(case, SHOWN) for _ in range(2))
    assert first == second


def test_the_map_has_every_step():
    agent = LangGraphAgent(AgentSteps(FakeChat([]), SETTINGS, []))
    picture = agent.picture()
    for step in set(Step) - {Step.STOP}:
        assert step.value in picture
    assert os.environ["LANGSMITH_TRACING"] == "false"

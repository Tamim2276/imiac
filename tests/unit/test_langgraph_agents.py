"""The whole agent with a fake LLM: the steps, their rules, and the map that connects them."""

import os
from pathlib import Path

import pytest
from fakes import FakeChat, call, make_case

from whyfail.adapters.langgraph_agents import MOST_STEPS, LangGraphAgent
from whyfail.adapters.settings import load_agent_settings
from whyfail.application.agent_checks import Clue
from whyfail.application.agent_questions import AgentKind, questions_for
from whyfail.application.agent_run import Remark, as_record
from whyfail.application.agent_steps import AgentSteps, Step
from whyfail.application.ports import ChatError, Reply
from whyfail.domain.causes import Action, Bug, Cause, DataState, FaultyPart, GameState
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import OF_THE_BALLS, Measure

SETTINGS = load_agent_settings(Path(__file__).parents[2] / "configs/agent.yaml")
TEXTS = SETTINGS.texts
HIDDEN = Label(LabelKind.HIDDEN)
SHOWN = Label(LabelKind.TRUE, "IPL 2016")
CHECK = call("compare_periods")
ANSWER = {
    "reason": "The totals did not change.",
    "data": "wrong",
    "faulty_part": "runs",
    "game": "same",
    "action": "repair",
}
SUBMIT = call("submit_answer", **ANSWER, evidence=["swaps_without_run_10", "total"])
AT_ONCE = call("submit_answer", **ANSWER, evidence=[])  # without any check
GUESS = call("guess_season", season="IPL 2020")
TALK = Reply(text="Let me think.")


@pytest.fixture(scope="module")
def case():
    return make_case()


def investigate(case, *sessions, label=SHOWN, kind=AgentKind.SINGLE):
    chat = FakeChat(sessions)
    agent = LangGraphAgent(AgentSteps(kind, chat, SETTINGS, ["IPL 2016", "IPL 2020"]))
    return agent.investigate(case, label), chat


def results(chat):
    """Everything that the LLM got back from its function calls."""
    return [r.content for kind, sent in chat.received if kind == "results" for r in sent]


def messages(chat):
    """The first message of every session."""
    kinds = [kind for kind, _ in chat.received]
    return [chat.received[at + 1][1] for at, kind in enumerate(kinds) if kind == "start"]


# One session for everything


def test_checks_and_then_the_answer(case):
    run, chat = investigate(case, [CHECK, call("worst_matches", period="B"), SUBMIT])
    assert (run.case_id, run.agent, run.llm, run.error) == ("practice_001", "single", "fake", "")
    assert [(one.number, one.function, one.asked_by) for one in run.checks] == [
        (1, "compare_periods", "everything"),
        (2, "worst_matches", "everything"),
    ]
    assert (run.answer.cause, run.answer.game) == (Cause.DATA_BROKE, GameState.SAME)
    assert (run.answer.faulty_part, run.answer.action) == (FaultyPart.RUNS, Action.REPAIR)
    assert run.answer.evidence == ("swaps_without_run_10", "total")
    assert run.answer.reason == "The totals did not change."
    assert [kind for kind, _ in chat.received] == ["start", "send", "results", "results", "close"]
    assert run.stats.input_tokens == 100


def test_the_llm_sees_the_alert_the_label_and_all_functions(case):
    run, chat = investigate(case, [AT_ONCE])
    (_, functions), (_, alert) = chat.received[:2]
    assert alert == run.alert.strip()
    assert len(functions) == 6
    assert functions[-1] == "submit_answer"
    assert "from IPL 2016" in alert
    errors = case.innings["predicted"] - case.innings["total"]
    for period, count in (("A", 8), ("B", 4)):
        own = errors[case.innings["period"] == period]
        assert (
            f"Period {period}: {count} matches, average error {own.abs().mean():.1f} runs" in alert
        )
        assert f"direction {own.mean():+.1f} runs" in alert
    assert f"at most {SETTINGS.max_checks['everything']}" in chat.systems[0]
    assert "- legal_balls_10: balls that count for the first 10 overs" in chat.systems[0]
    assert "{" not in alert + chat.systems[0]


def test_an_answer_without_any_check_is_possible(case):
    """An agent that answers from memory at once is a result, and not an error."""
    run, _ = investigate(case, [AT_ONCE])
    assert run.answer.evidence == ()
    assert run.checks == ()


def test_a_hidden_season_is_guessed_at_the_end_in_a_new_session(case):
    run, chat = investigate(case, [CHECK, SUBMIT], [GUESS], label=HIDDEN)
    assert run.season_guess == "IPL 2020"
    first, second = messages(chat)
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
    assert len(messages(chat)) == 1


@pytest.mark.parametrize("reply", [TALK, call("guess_season", season="last year")])
def test_a_useless_guess_is_empty(case, reply):
    run, _ = investigate(case, [CHECK, SUBMIT], [reply, TALK], label=HIDDEN)
    assert (run.season_guess, run.error) == ("", "")
    assert run.answer is not None


def test_after_the_last_check_only_the_answer_is_left(case):
    limit = SETTINGS.max_checks["everything"]
    run, chat = investigate(case, [CHECK] * (limit + 1) + [SUBMIT])
    assert len(run.checks) == limit
    assert results(chat)[limit - 2].count(TEXTS.last_check) == 0
    assert results(chat)[limit - 1].endswith(TEXTS.last_check)
    assert results(chat)[limit] == TEXTS.no_checks_left
    assert run.answer is not None


def test_an_llm_that_never_answers_is_stopped(case):
    run, chat = investigate(case, [TALK] * 100, label=HIDDEN)
    assert (run.answer, run.error, run.season_guess) == (None, "", "")
    assert len(run.said) == SETTINGS.max_replies
    assert chat.received[-1][0] == "close"


def test_a_wrong_call_gets_advice_and_costs_no_check(case):
    wrong = [call("find_bug"), call("compare_groups", group="team", measure="speed")]
    run, chat = investigate(case, [*wrong, CHECK, SUBMIT])
    assert [one.number for one in run.calls] == [None, None, 1, None]
    assert results(chat)[0].startswith("Not possible: there is no function find_bug")
    assert results(chat)[1].startswith("Not possible: measure must be one of")
    assert run.answer is not None


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"game": "bad luck"}, "Not saved: game must be one of"),
        ({"faulty_part": "none"}, "Not saved: choose a faulty_part if the data is wrong"),
        ({"evidence": "check 1"}, "Not saved: evidence must be a list"),
    ],
)
def test_a_broken_answer_can_be_corrected(case, change, problem):
    broken = call("submit_answer", **{**ANSWER, "evidence": ["total"], **change})
    run, chat = investigate(case, [CHECK, broken, SUBMIT])
    assert results(chat)[1].startswith(problem)
    assert run.answer.evidence == ("swaps_without_run_10", "total")


def test_an_agent_can_only_name_measures_that_it_has_seen(case):
    """`worst_matches` shows the total, but not how the batters change."""
    run, chat = investigate(case, [call("worst_matches", period="B"), SUBMIT, CHECK, SUBMIT])
    assert results(chat)[1] == (
        "Not saved: no check has shown swaps_without_run_10. Run one first, or leave it out"
    )
    assert run.answer is not None


def test_an_answer_must_wait_for_the_result_of_a_check(case):
    both = Reply(calls=(*CHECK.calls, *SUBMIT.calls))
    run, chat = investigate(case, [both, SUBMIT])
    assert results(chat)[1] == TEXTS.answer_too_early
    assert len(run.checks) == 1
    assert run.answer is not None


def test_the_first_of_two_answers_counts(case):
    (first,), (second,) = AT_ONCE.calls, call("submit_answer", "c2", **ANSWER, evidence=[]).calls
    second.arguments["game"] = "ends_higher"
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
    assert len(messages(chat)) == 1  # no guess


def test_a_lost_connection_during_the_guess_is_an_error_too(case):
    run, _ = investigate(case, [AT_ONCE], [ChatError("no reply")], label=HIDDEN)
    assert run.error == "no reply"


# One question, as an agent is usually built


CAUSE = call(
    "submit_answer",
    **{"reason": "The totals are higher.", "cause": "game_changed", "faulty_part": "none"},
    **{"action": "retrain", "evidence": [2]},
)


def look_at(measure):
    return call("compare_periods", measure=measure)


def test_the_normal_agent_looks_at_one_measure_at_a_time(case):
    sessions = [look_at("runs_10"), look_at("total"), CAUSE], [GUESS]
    run, chat = investigate(case, *sessions, label=HIDDEN, kind=AgentKind.NORMAL)
    assert (run.agent, run.season_guess, run.error) == ("normal", "IPL 2020", "")
    assert [one.asked_by for one in run.calls] == ["cause"] * 3
    assert (run.answer.cause, run.answer.action) == (Cause.GAME_CHANGED, Action.RETRAIN)
    assert run.answer.evidence == (2,)
    assert as_record(run)["answer"]["cause"] == "game_changed"
    assert messages(chat)[0] == f"{run.alert.strip()}\n{TEXTS.find_cause}"
    assert "- not_sure: you cannot find the cause." in chat.systems[0]
    assert f"at most {SETTINGS.max_checks['cause']}" in chat.systems[0]
    assert "stays_after_wicket_10" not in chat.systems[0]
    assert "- legal_balls_10: balls in the first 10 overs, without wides" in chat.systems[0]
    assert "{" not in chat.systems[0]


def test_the_normal_agent_can_only_name_checks_that_it_ran(case):
    sessions = [look_at("runs_10"), CAUSE, look_at("total"), CAUSE]
    run, chat = investigate(case, sessions, kind=AgentKind.NORMAL)
    assert results(chat)[1] == "Not saved: evidence must be numbers of your checks: [1]"
    assert run.answer.evidence == (2,)


def test_the_normal_agent_does_not_know_the_newest_measure(case):
    sessions = [look_at("stays_after_wicket_10"), look_at("runs_10"), look_at("total"), CAUSE]
    run, chat = investigate(case, sessions, kind=AgentKind.NORMAL)
    assert results(chat)[0].startswith("Not possible: measure must be one of: total")
    assert len(run.checks) == 2


# One session for every question

CLUE = {"rule": "Batters change ends after a run.", "reason": "There was no run."}
BROKEN_RULE = call("submit_answer", **CLUE, verdict="broken_rule")
DATA_REPORT = call(
    "submit_answer",
    **{"reason": "Batters change ends without a run.", "data": "wrong", "faulty_part": "runs"},
    evidence=["swaps_without_run_10"],
)
GAME_REPORT = call("submit_answer", reason="Same totals.", game="same", evidence=["total"])
REAL_CRICKET = call("submit_answer", **CLUE, verdict="real_cricket")
RIGHT_DATA = call("submit_answer", reason="", data="right", faulty_part="none", evidence=[])
ACTION = call("submit_answer", reason="Only the data is wrong.", action="repair")


@pytest.fixture(scope="module")
def broken_case():
    return make_case(bug=Bug.LOST_RUNS)


def run_split(case, clues, *more, label=SHOWN):
    """All questions in the right order. `more` are the sessions after them."""
    big = [CHECK, DATA_REPORT], [CHECK, GAME_REPORT], [ACTION]
    sessions = [*[[BROKEN_RULE]] * clues, *big, *more]
    return investigate(case, *sessions, label=label, kind=AgentKind.SPLIT)


@pytest.fixture(scope="module")
def number_of_clues(broken_case):
    steps = AgentSteps(AgentKind.SPLIT, FakeChat([]), SETTINGS, [])
    questions = steps.begin(broken_case, SHOWN).questions
    assert [one.name for one in questions[-3:]] == ["data", "game", "action"]
    assert {one.name for one in questions[:-3]} == {"clue"}
    return len(questions) - 3


def test_every_question_gets_its_own_session(broken_case, number_of_clues):
    run, chat = run_split(broken_case, number_of_clues, [GUESS], label=HIDDEN)
    starts = [len(sent) for kind, sent in chat.received if kind == "start"]
    assert starts == [*[1] * number_of_clues, 6, 3, 1, 1]
    assert (run.answer.cause, run.season_guess, run.error) == (Cause.DATA_BROKE, "IPL 2020", "")
    assert list(run.reports) == ["data", "game", "action"]
    assert len(run.clues) == number_of_clues
    assert run.stats.input_tokens == 100 * (number_of_clues + 4)
    asked_by = [one.asked_by.split(",")[0] for one in run.calls]
    assert asked_by == ["clue"] * number_of_clues + ["data"] * 2 + ["game"] * 2 + ["action"]


def test_the_program_joins_the_reports(broken_case, number_of_clues):
    run, _ = run_split(broken_case, number_of_clues)
    assert (run.answer.data, run.answer.game) == (DataState.WRONG, GameState.SAME)
    assert (run.answer.faulty_part, run.answer.action) == (FaultyPart.RUNS, Action.REPAIR)
    assert run.answer.evidence == ("swaps_without_run_10", "total")
    assert run.answer.reason == (
        "Batters change ends without a run. Same totals. Only the data is wrong."
    )


def test_the_first_and_the_last_questions_know_nothing_about_the_season(
    broken_case, number_of_clues
):
    """There, only the rules of cricket or the problems count. So memory cannot change them."""
    _, chat = run_split(broken_case, number_of_clues)
    sessions = [system + text for system, text in zip(chat.systems, messages(chat), strict=True)]
    data, game = sessions[number_of_clues:-1]
    for text in (*sessions[:number_of_clues], sessions[-1]):
        assert "IPL 2016" not in text
        assert "ALERT" not in text
    assert "IPL 2016" in data
    assert "IPL 2016" in game
    assert "In older matches, the average was 0." in "".join(sessions[:number_of_clues])


def test_what_was_found_is_in_the_next_message(broken_case, number_of_clues):
    run, chat = run_split(broken_case, number_of_clues)
    data, game, action = messages(chat)[number_of_clues:]
    assert all(message.startswith(run.alert.strip()) for message in (data, game))
    assert "- swaps_without_run_10: 0 in A" in data
    assert data.count(": broken_rule") == number_of_clues
    # Nobody gets the reasons, so that every question is answered with an own look at the data.
    report = "Report about the data: wrong, faulty part: runs"
    assert game.endswith(f"{report}\n\n{TEXTS.after_wrong_data}")
    assert action == f"{report}\n\nReport about the game: same"
    assert "{" not in data + game + action


def test_after_wrong_data_only_the_total_is_shown(broken_case, number_of_clues):
    """`runs_after_10` needs the recorded runs. A small LLM uses it, although it should not.

    The numbers of the alert need them too, so the message says that they mean nothing now.
    """
    game = [CHECK, call("compare_groups", group="team", measure="runs_after_10"), GAME_REPORT]
    sessions = [*[[BROKEN_RULE]] * number_of_clues, [CHECK, DATA_REPORT], game, [ACTION]]
    run, chat = investigate(broken_case, *sessions, kind=AgentKind.SPLIT)
    first, second = run.checks
    assert (first.asked_by, second.asked_by) == ("data", "game")
    assert first.result.count("\n") == 2 + len(Measure) - 1
    assert "The measures that are still right" in second.result
    assert second.result.count("\n") == 2
    assert "\ntotal | " in second.result
    assert "Not possible: runs_after_10 needs the wrong data. Use one of: total" in results(chat)
    instructions = chat.systems[number_of_clues + 1]
    assert instructions.endswith("- total: final total after 20 overs")


def test_without_a_broken_rule_nobody_must_find_a_wrong_part(broken_case, number_of_clues):
    """A small LLM finds a "wrong part" in right data, too. So this question is not asked."""
    sessions = [*[[REAL_CRICKET]] * number_of_clues, [CHECK, GAME_REPORT], [ACTION]]
    run, chat = investigate(broken_case, *sessions, kind=AgentKind.SPLIT)
    assert (run.answer.data, run.answer.faulty_part) == (DataState.RIGHT, FaultyPart.NONE)
    assert run.answer.reason.startswith("The recorded balls break no rule of cricket.")
    assert run.answer.evidence == ("total",)
    assert [one.asked_by for one in run.checks] == ["game"]
    game = messages(chat)[number_of_clues]
    assert game.endswith("Report about the data: right, faulty part: none")
    assert "All measures, one value for each match" in run.checks[0].result
    assert "- runs_after_10: " in chat.systems[number_of_clues]


def test_without_a_clue_the_first_question_is_about_the_game(case):
    run, chat = investigate(case, [CHECK, GAME_REPORT], [ACTION], kind=AgentKind.SPLIT)
    assert (list(run.clues), list(run.reports)) == ([], ["data", "game", "action"])
    assert run.answer.data is DataState.RIGHT
    assert len(chat.systems) == 2


def test_the_big_question_can_still_find_that_the_data_is_right(broken_case, number_of_clues):
    """One broken rule is enough to look at the data again, with all measures."""
    small = [[BROKEN_RULE], *[[REAL_CRICKET]] * (number_of_clues - 1)]
    sessions = [*small, [RIGHT_DATA], [CHECK, GAME_REPORT], [ACTION]]
    run, chat = investigate(broken_case, *sessions, kind=AgentKind.SPLIT)
    data = messages(chat)[number_of_clues]
    assert (data.count(": broken_rule"), data.count(": real_cricket")) == (1, number_of_clues - 1)
    assert run.answer.data is DataState.RIGHT


def test_a_check_of_another_question_cannot_be_used(case):
    sessions = [call("worst_matches", period="B"), CHECK, GAME_REPORT], [ACTION]
    _, chat = investigate(case, *sessions, kind=AgentKind.SPLIT)
    assert (
        "Not possible: there is no function worst_matches."
        " Use one of: compare_periods, compare_groups"
    ) in results(chat)


def test_every_question_has_its_own_limit(broken_case, number_of_clues):
    checks = [CHECK] * (SETTINGS.max_checks["data"] + 1)
    big = [*checks, DATA_REPORT], [CHECK, GAME_REPORT], [ACTION]
    sessions = [*[[BROKEN_RULE]] * number_of_clues, *big]
    run, chat = investigate(broken_case, *sessions, kind=AgentKind.SPLIT)
    assert results(chat)[SETTINGS.max_checks["data"]] == TEXTS.no_checks_left
    assert len(run.checks) == SETTINGS.max_checks["data"] + 1
    assert [one.number for one in run.checks][-1] == len(run.checks)
    assert run.answer is not None


def test_the_last_question_has_no_checks(case):
    sessions = [CHECK, GAME_REPORT], [CHECK, ACTION]
    run, chat = investigate(case, *sessions, kind=AgentKind.SPLIT)
    assert results(chat)[-1] == TEXTS.no_checks_left
    assert run.answer is not None


def test_without_a_report_there_is_no_next_question(case):
    run, chat = investigate(case, [TALK] * 100, label=HIDDEN, kind=AgentKind.SPLIT)
    assert (run.answer, run.error, run.season_guess) == (None, "", "")
    assert len(messages(chat)) == 1


@pytest.mark.parametrize("other", [BROKEN_RULE, REAL_CRICKET])
def test_a_clue_without_an_answer_does_not_stop_the_run(broken_case, number_of_clues, other):
    """Then the question about the data is always asked. It shows all measures."""
    sessions = [
        *([TALK] * SETTINGS.max_replies, *[[other]] * (number_of_clues - 1)),
        *([CHECK, DATA_REPORT], [CHECK, GAME_REPORT], [ACTION]),
    ]
    run, chat = investigate(broken_case, *sessions, kind=AgentKind.SPLIT)
    assert len(run.clues) == number_of_clues - 1
    verdict = f": {other.calls[0].arguments['verdict']}"
    assert messages(chat)[number_of_clues].count(verdict) == number_of_clues - 1
    assert run.answer.data is DataState.WRONG


def test_a_lost_connection_stops_all_questions(broken_case):
    run, chat = investigate(broken_case, [ChatError("no reply")], kind=AgentKind.SPLIT)
    assert (run.error, run.answer) == ("no reply", None)
    assert chat.received[-1][0] == "close"


# All agents


@pytest.mark.parametrize(
    ("kind", "sessions"),
    [
        (AgentKind.NORMAL, [[look_at("runs_10"), look_at("total"), CAUSE]]),
        (AgentKind.ONE_PROMPT, [[CAUSE]]),
        (AgentKind.SINGLE, [[CHECK, SUBMIT]]),
        (AgentKind.SPLIT, [[CHECK, GAME_REPORT], [ACTION]]),
    ],
)
def test_every_case_starts_from_zero(case, kind, sessions):
    chat = FakeChat(sessions * 2)
    agent = LangGraphAgent(AgentSteps(kind, chat, SETTINGS, []))
    first, second = (agent.investigate(case, SHOWN) for _ in range(2))
    assert first.answer
    assert first == second


def test_even_the_longest_run_stays_below_the_limit_of_langgraph():
    clues = [Clue(measure, "0", "1") for measure in OF_THE_BALLS]
    for kind in AgentKind:
        sessions = len(questions_for(kind, clues)) + 1  # one more for the guess
        assert MOST_STEPS > sessions * (SETTINGS.max_replies + 2)


def test_the_map_has_every_step():
    agent = LangGraphAgent(AgentSteps(AgentKind.SPLIT, FakeChat([]), SETTINGS, []))
    picture = agent.picture()
    for step in set(Step) - {Step.STOP}:
        assert step.value in picture
    assert os.environ["LANGSMITH_TRACING"] == "false"

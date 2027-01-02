"""Stage 2: the guided agent with the rules of an LLM. Only its checks differ from the old one."""

from pathlib import Path

import pandas as pd
import pytest
from fakes import FakeChat, call, make_case

from whyfail.adapters.langgraph_agents import LangGraphAgent
from whyfail.adapters.settings import load_agent_settings
from whyfail.application.agent_questions import AgentKind, questions_for
from whyfail.application.agent_run import as_record
from whyfail.application.agent_steps import everything_said
from whyfail.application.own_checks import (
    COLUMNS,
    OwnAgent,
    OwnCheckSteps,
    OwnMeasure,
    everything_said_with,
    own_questions,
    rules_to_show,
)
from whyfail.application.write_rules import Counts, Rule
from whyfail.domain.causes import Bug, Cause
from whyfail.domain.labels import Label, LabelKind

SETTINGS = load_agent_settings(Path(__file__).parents[2] / "configs/agent.yaml")
HIDDEN = Label(LabelKind.HIDDEN)
RULES = (
    Rule("zero_runs", "one_value", "Not every ball has 0 runs.", "balls with 0 runs", "..."),
    Rule("odd_overs", "one_value", "An over number is at most 10.", "balls after over 10", "..."),
    Rule("no_code", "one_value", "This one has an error.", "nothing", "error"),
)
CHECK = call("compare_periods")
BROKEN = call("submit_answer", rule="", reason="", verdict="broken_rule")
POSSIBLE = call("submit_answer", rule="", reason="", verdict="real_cricket")
DATA = {"reason": "Too many zeros.", "data": "wrong", "faulty_part": "runs"}
GAME = {"reason": "Same totals.", "game": "same"}
ACTION = call("submit_answer", reason="Repair it.", action="repair")
GUESS = call("guess_season", season="IPL 2020")


def data_report(*evidence, **changes):
    return call("submit_answer", **DATA | changes, evidence=list(evidence))


def game_report(*evidence):
    return call("submit_answer", **GAME, evidence=list(evidence))


class FakeRunner:
    """Counts the balls with 0 runs and the balls after over 10, without a box."""

    def count(self, rules, innings, balls):
        assert {"predicted", "period"}.isdisjoint(innings)
        by_match = balls.groupby("match")
        table = {
            "zero_runs": by_match["runs"].apply(lambda runs: float((runs == 0).sum())),
            "odd_overs": by_match["over"].apply(lambda over: float((over > 10).sum())),
        }
        table = pd.DataFrame(table).loc[innings["match"]]
        return Counts(table, {rule.name: "NameError" for rule in rules if rule.code == "error"})


def investigate(case, *sessions, agent=OwnAgent.SPLIT):
    chat = FakeChat(sessions)
    steps = OwnCheckSteps(agent, chat, SETTINGS, ["IPL 2020"], RULES, FakeRunner())
    return LangGraphAgent(steps).investigate(case, HIDDEN), chat


def told(chat):
    return [one.content for kind, sent in chat.received if kind == "results" for one in sent]


@pytest.fixture(scope="module")
def broken():
    return make_case(bug=Bug.LOST_RUNS)


def test_a_rule_that_moved_becomes_a_small_question(broken):
    run, chat = investigate(
        broken,
        [BROKEN],
        [CHECK, data_report("zero_runs", "total")],
        [CHECK, game_report("total")],
        [ACTION],
        [GUESS],
    )
    assert (run.agent, run.error) == ("split_own_checks", "")
    assert run.answer.cause is Cause.DATA_BROKE
    assert run.answer.evidence == ("zero_runs", "total")
    first = chat.received[1][1]
    assert "count for each match: balls with 0 runs." in first
    assert [name.split(":")[0] for name in run.clues] == ["zero_runs"]
    assert as_record(run)["answer"]["evidence"] == ("zero_runs", "total")


def test_it_sees_its_rules_and_the_columns_but_no_other_measure_of_ours(broken):
    run, chat = investigate(
        broken, [BROKEN], [CHECK, data_report()], [CHECK, game_report()], [ACTION], [GUESS]
    )
    data, game = told(chat)
    names = [line.split(" | ")[0] for line in data.splitlines()[2:]]
    assert names[:-1] == [*COLUMNS, "zero_runs"]  # no match breaks the rule odd_overs
    assert data.startswith("Check 1. All measures, ")
    # After wrong runs, only the official total is right.
    assert game.startswith("Check 2. The measures that are still right, ")
    assert [line.split(" | ")[0] for line in game.splitlines()[2:]] == ["total"]
    everything = str(chat.systems) + str(chat.received)
    for ours in ("legal_balls_10", "swaps_without_run_10", "stays_after_wicket_10", "batters_10"):
        assert ours not in everything
    assert run.answer is not None


def test_a_rule_with_an_error_is_left_out_and_logged(broken):
    run, _ = investigate(broken, [BROKEN], [data_report()], [game_report()], [ACTION], [GUESS])
    problem = run.calls[0]
    assert (problem.function, problem.number, problem.asked_by) == ("no_code", None, "program")
    assert "NameError" in problem.result


def test_without_a_clue_or_with_a_real_one_the_data_is_right(broken):
    run, chat = investigate(make_case(), [game_report()], [ACTION], [GUESS])
    assert run.reports["data"].data == "right"
    assert "Your question: is the game" in chat.systems[0]
    run, _ = investigate(broken, [POSSIBLE], [game_report()], [ACTION], [GUESS])
    assert run.reports["data"].data == "right"


@pytest.mark.parametrize(
    ("evidence", "problem"),
    [
        (["swaps_without_run_10"], "must be names of measures"),
        (["zero_runs"], "no check has shown zero_runs"),
        (["total", "predicted", "runs_10", "zero_runs"], "at most 3"),
    ],
)
def test_wrong_evidence_is_not_saved(broken, evidence, problem):
    run, chat = investigate(
        broken,
        [BROKEN],
        [data_report(*evidence), data_report()],
        [game_report()],
        [ACTION],
        [GUESS],
    )
    assert problem in told(chat)[0]
    assert run.answer.evidence == ()


def test_groups_can_be_compared_by_an_own_rule(broken):
    groups = call("compare_groups", group="team", measure="zero_runs")
    run, chat = investigate(
        broken,
        [BROKEN],
        [groups, data_report("zero_runs")],
        [groups, game_report()],
        [ACTION],
        [GUESS],
    )
    assert "zero_runs for each team" in told(chat)[0]
    assert "zero_runs needs the wrong data" in told(chat)[1]
    assert run.answer.evidence == ("zero_runs",)


def test_the_questions_and_texts_are_those_of_the_split_agent():
    own = own_questions([], [*COLUMNS, OwnMeasure("zero_runs")])
    old = questions_for(AgentKind.SPLIT, [])
    assert [(one.name, one.form) for one in own] == [(one.name, one.form) for one in old]
    for new, before in zip(own, old, strict=True):
        assert [one.name for one in new.functions] == [one.name for one in before.functions]
        assert [one.description for one in new.functions] == [
            one.description for one in before.functions
        ]
    evidence = own[0].functions[-1].parameters["properties"]["evidence"]["items"]["enum"]
    assert evidence == [*COLUMNS, "zero_runs"]
    first, second = (
        everything_said_with(OwnAgent.SPLIT, rules, SETTINGS) for rules in (RULES, RULES[:1])
    )
    assert first != second


def test_only_rules_that_say_something_are_shown():
    period = pd.Series(["A", "A", "B", "B"], index=list("wxyz"))
    counts = pd.DataFrame(
        {
            "never": [0, 0, 0, 0],
            "small": [1, 2, 2, 2],
            "large": [0, 1, 7, 8],
            "same_as_large": [0, 1, 7, 8],
        },
        index=period.index,
    )
    assert list(rules_to_show(counts, period)) == ["large", "small"]
    assert list(rules_to_show(counts[["never"]], period)) == []
    many = pd.DataFrame({f"rule_{at}": [0, 0, 1, at + 1] for at in range(40)}, index=period.index)
    assert rules_to_show(many, period).shape == (4, 25)


def test_the_agent_hears_how_many_rules_are_left_out(broken):
    run, chat = investigate(
        broken, [BROKEN], [CHECK, data_report()], [game_report()], [ACTION], [GUESS]
    )
    data = told(chat)[0]
    assert "odd_overs" not in data
    assert data.endswith("(1 more checks say nothing new, so they are not shown)")
    assert run.answer is not None


# One prompt with the same checks

ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}


def test_one_prompt_reads_the_table_of_the_split_agent(broken):
    _, split = investigate(
        broken, [BROKEN], [CHECK, data_report()], [game_report()], [ACTION], [GUESS]
    )
    final = call("submit_answer", **ANSWER, evidence=[1])
    run, chat = investigate(broken, [final], [GUESS], agent=OwnAgent.ONE_PROMPT)
    assert (run.agent, run.error) == ("one_prompt_own_checks", "")
    assert run.answer.cause is Cause.DATA_BROKE
    assert chat.received[0] == ("start", ["submit_answer"])
    table = told(split)[0]
    assert table in chat.received[1][1]
    # It reads what each rule counts, and nothing about a rule that is not in the table.
    assert "- zero_runs: balls with 0 runs" in chat.systems[0]
    assert "odd_overs" not in chat.systems[0]
    assert [one.function for one in run.calls] == ["no_code", "compare_periods", "submit_answer"]


def test_one_prompt_keeps_its_old_text_and_form():
    own = everything_said_with(OwnAgent.ONE_PROMPT, RULES, SETTINGS)
    old = everything_said(AgentKind.ONE_PROMPT, SETTINGS)
    assert {name: said for name, said in own.items() if name != "rules"} == old
    assert own != everything_said_with(OwnAgent.SPLIT, RULES, SETTINGS)


def test_the_evidence_of_one_prompt_is_the_number_of_the_table(broken):
    wrong, right = (call("submit_answer", **ANSWER, evidence=[number]) for number in (2, 1))
    run, chat = investigate(broken, [wrong, right], [GUESS], agent=OwnAgent.ONE_PROMPT)
    assert "evidence must be numbers of your checks: [1]" in told(chat)[0]
    assert run.answer.evidence == (1,)

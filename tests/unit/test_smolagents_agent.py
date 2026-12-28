"""The real smolagents package with a fake LLM and a fake box."""

import json
import os
from pathlib import Path

import pytest
from fakes import FakeChat, call, make_case

from whyfail.adapters.python_box import BoxError, BoxReply, CodeStoppedError
from whyfail.adapters.settings import load_agent_settings, load_outside_agent_settings
from whyfail.adapters.smolagents_agent import SmolagentsAgent
from whyfail.application.agent_run import as_record, describe_run
from whyfail.application.ports import ChatError, FunctionCall, Reply
from whyfail.domain.causes import Cause
from whyfail.domain.labels import Label, LabelKind

ROOT = Path(__file__).parents[2]
TEXTS = load_agent_settings(ROOT / "configs/agent.yaml")
SETTINGS = load_outside_agent_settings(ROOT / "configs/outside_agent.yaml").agent
ANSWER = {"cause": "data_broke", "faulty_part": "runs", "action": "repair", "reason": "Lost runs."}
FINAL = BoxReply(output=ANSWER, final=True)
HIDDEN = Label(LabelKind.HIDDEN)


class FakeBox:
    def __init__(self, replies):
        self.replies = list(replies)
        self.code, self.tables, self.closed = [], {}, False

    def open(self, tables):
        self.tables = dict(tables)

    def run(self, code):
        self.code.append(code)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        self.closed = True


def step(code, thought="Let me look."):
    return call("run_code", thought=thought, code=code)


def investigate(replies, box_replies, label=HIDDEN, settings=SETTINGS):
    chat, box = FakeChat([replies]), FakeBox(box_replies)
    run = SmolagentsAgent(chat, TEXTS, settings, lambda: box).investigate(make_case(), label)
    return run, chat, box


def test_it_runs_code_and_gives_an_answer():
    run, chat, box = investigate(
        [step("print(1)"), step("final_answer(x)")], [BoxReply(logs="1\n"), FINAL]
    )
    assert run.answer.cause is Cause.DATA_BROKE
    assert not run.error
    assert box.code == ["print(1)", "final_answer(x)"]
    assert set(box.tables) == {"innings", "balls"}
    assert box.closed
    assert [one.arguments["thought"] for one in run.calls] == ["Let me look."] * 2
    assert "1" in run.calls[0].result
    assert run.stats.replies == 1  # what the fake chat reports
    assert "final_answer(x)" in describe_run(as_record(run))
    json.dumps(as_record(run))


def test_it_uses_the_instructions_of_smolagents_and_our_task():
    _, chat, _ = investigate([step("final_answer(x)")], [FINAL])
    assert chat.systems[0].startswith("You are an expert assistant who can solve any task")
    assert "'pandas'" in chat.systems[0]
    assert "as a call of the function `run_code`" in chat.systems[0]
    assert chat.received[0] == ("start", ["run_code"])
    kind, message = chat.received[1]
    assert kind == "send"
    assert "ALERT in period B" in message


def test_the_llm_gets_only_the_news():
    _, chat, _ = investigate(
        [step("print(1)"), step("final_answer(x)")], [BoxReply(logs="one\n"), FINAL]
    )
    kind, results = chat.received[2]
    assert kind == "results"
    assert len(results) == 1
    assert results[0].content.startswith("Observation:\nExecution logs:\none")
    assert "ALERT" not in results[0].content


def test_errors_of_the_code_go_back_to_the_llm():
    run, chat, _ = investigate(
        [step("bad"), step("slow"), step("final_answer(x)")],
        [BoxReply(logs="so far", error="NameError: bad"), CodeStoppedError("too slow"), FINAL],
    )
    first, second = (chat.received[at][1][0].content for at in (2, 3))
    assert "so far\nNameError: bad" in first
    assert "too slow" in second
    assert run.answer and not run.error


def test_a_wrong_form_is_explained_and_the_llm_tries_again():
    wrong = BoxReply(output={**ANSWER, "cause": "rain"}, final=True)
    run, chat, _ = investigate([step("final_answer(1)"), step("final_answer(2)")], [wrong, FINAL])
    assert "cause must be one of" in chat.received[2][1][0].content
    assert run.answer.cause is Cause.DATA_BROKE


def test_a_reply_without_a_call_is_answered_with_a_message():
    run, chat, _ = investigate([Reply(text="I think..."), step("final_answer(x)")], [FINAL])
    kind, message = chat.received[2]
    assert kind == "send"
    assert "Error" in message
    assert message.endswith("Call run_code for your next step.")
    assert run.said[0].text == "I think..."
    assert run.answer


def test_a_spoken_step_counts_if_it_is_complete():
    spoken = '```json\n{"thought": "done", "code": "final_answer(x)"}\n```'
    run, _, box = investigate([Reply(text=spoken)], [FINAL])
    assert box.code == ["final_answer(x)"]
    assert run.answer.cause is Cause.DATA_BROKE


def test_after_a_spoken_step_the_llm_gets_the_output_and_a_reminder():
    spoken = '{"thought": "look", "code": "print(1)"}'
    _, chat, _ = investigate(
        [Reply(text=spoken), step("final_answer(x)")], [BoxReply(logs="one\n"), FINAL]
    )
    kind, message = chat.received[2]
    assert kind == "send"
    assert "one" in message
    assert message.endswith("Call run_code for your next step.")


def test_of_two_calls_only_the_first_one_runs():
    two = Reply(
        calls=tuple(
            FunctionCall(name, "run_code", {"thought": "", "code": name}) for name in ("a", "b")
        )
    )
    _, chat, box = investigate([two, step("final_answer(x)")], [BoxReply(), FINAL])
    assert box.code == ["a", "final_answer(x)"]
    results = chat.received[2][1]
    assert [one.call_id for one in results] == ["a", "b"]
    assert "one step at a time" in results[1].content


def test_without_an_answer_in_time_the_run_is_finished():
    settings = type(SETTINGS)(SETTINGS.task, 2, 100, SETTINGS.packages)
    run, chat, box = investigate([step("1"), step("2")], [BoxReply()] * 2, settings=settings)
    assert run.answer is None and not run.error
    assert len(box.code) == 2
    assert [kind for kind, _ in chat.received] == ["start", "send", "results", "close"]


def test_a_lost_connection_is_a_failed_run():
    run, _, box = investigate([step("1"), ChatError("no reply")], [BoxReply()])
    assert run.error == "no reply"
    assert run.answer is None
    assert len(run.calls) == 1
    assert box.closed


def test_a_full_session_is_finished_without_an_answer():
    full = ChatError("Ollama error 400: exceeds the available context size")
    run, _, _ = investigate([step("1"), full], [BoxReply()])
    assert run.answer is None and not run.error
    assert "context" in run.said[0].text


def test_a_broken_box_is_a_failed_run():
    replies = [BoxError("the box did not start"), FINAL]
    run, _, _ = investigate([step("1"), step("final_answer(x)")], replies)
    assert run.error == "the box did not start"
    assert run.answer is None


def test_long_outputs_are_cut():
    settings = type(SETTINGS)(SETTINGS.task, 5, 100, SETTINGS.packages)
    _, chat, _ = investigate(
        [step("1"), step("final_answer(x)")], [BoxReply(logs="x" * 5000), FINAL], settings=settings
    )
    assert len(chat.received[2][1][0].content) < 400


def test_smolagents_does_not_load_our_key(monkeypatch):
    assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"


@pytest.mark.parametrize("season", ["IPL 2023", "IPL 2011"])
def test_the_season_is_in_the_alert_only(season):
    label = Label(LabelKind.FAMOUS_WRONG, season)
    run, chat, _ = investigate([step("final_answer(x)")], [FINAL], label=label)
    assert chat.received[1][1].count(season) == 1
    assert season in run.alert

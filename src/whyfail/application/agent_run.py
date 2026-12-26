"""The record of one agent run: what the LLM asked, what it got back, and its answer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from whyfail.application.ports import RunStats
from whyfail.domain.cases import Case
from whyfail.domain.diagnosis import Diagnosis
from whyfail.domain.labels import Label

SAVED = "Saved."  # the reply to an accepted answer


@dataclass(frozen=True)
class CallRecord:
    """A function call and its result. Only a real check has a number."""

    function: str
    arguments: Mapping[str, Any]
    result: str
    number: int | None = None


@dataclass(frozen=True)
class Remark:
    """What the LLM wrote or spoke. `after` is the number of function calls before it."""

    text: str
    after: int


@dataclass(frozen=True)
class AgentRun:
    """One agent on one case with one label.

    `alert` is the first message to the LLM. `error` is a technical problem, for example a lost
    connection: such a run must be done again. A run without an error and without an answer is
    finished, and counts as a wrong answer.
    """

    case_id: str
    label: Label
    agent: str
    llm: str
    alert: str = ""
    calls: tuple[CallRecord, ...] = ()
    said: tuple[Remark, ...] = ()
    answer: Diagnosis | None = None
    season_guess: str = ""
    stats: RunStats = RunStats()
    error: str = ""

    @property
    def checks(self) -> tuple[CallRecord, ...]:
        return tuple(call for call in self.calls if call.number is not None)


class Agent(Protocol):
    """An agent investigates one case. It gets nothing but the case and the label."""

    name: str

    def investigate(self, case: Case, label: Label) -> AgentRun:
        """Run the whole investigation. A technical problem is saved in the run."""


def as_record(run: AgentRun) -> dict[str, Any]:
    """The run as plain values, for the log file."""
    return {
        "case": run.case_id,
        "agent": run.agent,
        "llm": run.llm,
        "label": run.label.kind.value,
        "season_shown": run.label.season,
        "fact_shown": run.label.fact,
        "alert": run.alert,
        "calls": [asdict(call) for call in run.calls],
        "said": [asdict(remark) for remark in run.said],
        "answer": asdict(run.answer) if run.answer else None,
        "season_guess": run.season_guess,
        **asdict(run.stats),
        "error": run.error,
    }


def describe_run(record: Mapping[str, Any]) -> str:
    """A run from the log as text, to read it from start to end."""
    season = record["season_shown"] or "hidden"
    lines = [f"{record['case']}, {record['llm']}, {record['agent']} agent, season: {season}"]
    lines += ["", _indent(record["alert"])]
    for position, call in enumerate([*record["calls"], None]):
        said = [remark["text"] for remark in record["said"] if remark["after"] == position]
        lines += [part for text in said for part in ("", "The LLM said:", _indent(text))]
        if call and call["result"] != SAVED:  # the answer is shown at the end
            lines += ["", _describe_call(call)]
    lines += ["", short_answer(record)]
    if record["answer"]:
        lines.append(f"Reason: {record['answer']['reason']}")
    if record["season_guess"]:
        lines.append(f"Guess for the hidden season: {record['season_guess']}")
    return "\n".join(lines)


def short_answer(record: Mapping[str, Any]) -> str:
    """The answer in one line."""
    if record["error"]:
        return f"Failed: {record['error']}"
    answer = record["answer"]
    if answer is None:
        return "Finished without an answer"
    checks = ", ".join(str(number) for number in answer["evidence"]) or "none"
    return (
        f"Answer: {answer['cause']}, faulty part: {answer['faulty_part']},"
        f" action: {answer['action']}, evidence: checks {checks}"
    )


def _describe_call(call: Mapping[str, Any]) -> str:
    name = f"Check {call['number']}" if call["number"] else "Refused"
    values = ", ".join(f"{key}={value}" for key, value in call["arguments"].items())
    return f"{name}: {call['function']}({values})\n{_indent(call['result'])}"


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())

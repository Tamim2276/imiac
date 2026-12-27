"""The record of one agent run: what the LLM asked, what it got back, and its answer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Protocol

from whyfail.application.ports import RunStats
from whyfail.domain.cases import Case
from whyfail.domain.diagnosis import (
    ActionReport,
    ClueReport,
    DataReport,
    DirectAnswer,
    FinalAnswer,
    GameReport,
    read_answer,
)
from whyfail.domain.labels import Label

SAVED = "Saved."  # the reply to an accepted answer

Report = DataReport | GameReport | ActionReport


@dataclass(frozen=True)
class CallRecord:
    """A function call and its result. Only a real check has a number.

    `asked_by` is the title of the question that the LLM worked on, or "program" if the program ran
    the check.
    """

    function: str
    arguments: Mapping[str, Any]
    result: str
    number: int | None = None
    asked_by: str = ""


@dataclass(frozen=True)
class Remark:
    """What the LLM wrote or spoke. `after` is the number of function calls before it."""

    text: str
    after: int


@dataclass(frozen=True)
class AgentRun:
    """One agent on one case with one label.

    `alert` is the message about the failed model. `clues` has the answers to the small questions,
    `reports` those to the big ones, and `answer` is the final one. Only the blind-first agent has a
    `first_answer`, from before it knew the season. `error` is a technical problem, for example a
    lost connection: such a run must be done again. A run without an error and without an answer is
    finished, and counts as a wrong answer.
    """

    case_id: str
    label: Label
    agent: str
    llm: str
    alert: str = ""
    calls: tuple[CallRecord, ...] = ()
    said: tuple[Remark, ...] = ()
    clues: Mapping[str, ClueReport] = field(default_factory=dict)
    reports: Mapping[str, Report] = field(default_factory=dict)
    first_answer: FinalAnswer | None = None
    answer: FinalAnswer | None = None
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
        "clues": {clue: asdict(report) for clue, report in run.clues.items()},
        "reports": {name: asdict(report) for name, report in run.reports.items()},
        "first_answer": _answer_as_record(run.first_answer),
        "answer": _answer_as_record(run.answer),
        "season_guess": run.season_guess,
        **asdict(run.stats),
        "error": run.error,
    }


def _answer_as_record(answer: FinalAnswer | None) -> dict[str, Any] | None:
    return {"cause": answer.cause, **asdict(answer)} if answer else None


def continue_run(run: AgentRun, record: Mapping[str, Any]) -> AgentRun:
    """Start where a finished run of the normal agent ended: with its checks and its answer.

    The answer stays if the LLM gives no new one. The costs of the old run are not counted again.
    """
    answer = read_answer(DirectAnswer, record["answer"]) if record["answer"] else None
    calls = tuple(CallRecord(**call) for call in record["calls"])
    return replace(run, calls=calls, first_answer=answer, answer=answer)


def conclusion(report: DataReport | GameReport) -> str:
    """The result of a big question in a few words, without its reason."""
    if isinstance(report, GameReport):
        return report.game.value
    return f"{report.data}, faulty part: {report.faulty_part}"


def describe_run(record: Mapping[str, Any]) -> str:
    """A run from the log as text, to read it from start to end."""
    season = record["season_shown"] or "hidden"
    lines = [f"{record['case']}, {record['llm']}, {record['agent']} agent, season: {season}"]
    lines += ["", _indent(record["alert"])]
    asked_by = ""
    for position, call in enumerate([*record["calls"], None]):
        if call and call.get("asked_by", "") != asked_by:
            asked_by = call["asked_by"]
            lines += ["", f"--- Question: {asked_by} ---"]
        said = [remark["text"] for remark in record["said"] if remark["after"] == position]
        lines += [part for text in said for part in ("", "The LLM said:", _indent(text))]
        if call:
            lines += ["", _describe_call(call)]
    if first := record.get("first_answer"):
        lines += ["", f"Before it knew the season: {_describe_answer(first)}"]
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
    if record["answer"] is None:
        return "Finished without an answer"
    return f"Answer: {_describe_answer(record['answer'])}"


def describe_answer(answer: FinalAnswer | None) -> str:
    """An answer with its reason, for an LLM."""
    if answer is None:
        return "no answer"
    return f"cause: {_describe_answer(_answer_as_record(answer))}\nreason: {answer.reason}"


def _describe_answer(answer: Mapping[str, Any]) -> str:
    evidence = ", ".join(str(one) for one in answer["evidence"]) or "none"
    return (
        f"{answer['cause']}, faulty part: {answer['faulty_part']},"
        f" action: {answer['action']}, evidence: {evidence}"
    )


def _describe_call(call: Mapping[str, Any]) -> str:
    kind = "Saved" if call["result"] == SAVED else "Not accepted"
    name = f"Check {call['number']}" if call["number"] else kind
    values = ", ".join(f"{key}={value}" for key, value in call["arguments"].items())
    result = "" if call["result"] == SAVED else f"\n{_indent(call['result'])}"
    return f"{name}: {call['function']}({values}){result}"


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())

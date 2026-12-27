"""Run agents on many cases, and save every run at once.

The whole experiment is a list of planned runs. A run that is finished in the log is skipped. So the
program can stop at any time, and go on later.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import nan
from typing import Any

import pandas as pd

from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_run import Agent, AgentRun, as_record
from whyfail.application.ports import RunLog
from whyfail.domain.cases import Case
from whyfail.domain.labels import Label, LabelKind

Record = Mapping[str, Any]
TRIES = 2  # a failed run is repeated once


class NoAnswerError(Exception):
    """The LLM fails again and again, for example because the internet is down for hours."""


@dataclass(frozen=True)
class RunStep:
    """All these agents with all these labels, on every case.

    `cases` takes only so many of them, spread evenly. With `times`, every run is repeated.
    """

    agents: tuple[AgentKind, ...]
    labels: tuple[LabelKind, ...]
    llms: tuple[str, ...]
    cases: int | None = None
    times: int = 1


@dataclass(frozen=True)
class PlannedRun:
    """`time` is 2 for the second run of the same case."""

    case: str
    agent: AgentKind
    label: Label
    time: int = 1


def setup_name(*parts: object) -> str:
    """A short code for prompts and settings. If one word changes, the code changes too."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def run_cases(
    agent: Agent, cases: Iterable[Case], label: Label, log: RunLog, setup: str
) -> Iterator[dict[str, Any]]:
    """Investigate one case after the other. Every run is saved before the next one starts."""
    for case in cases:
        record = {"setup": setup, **as_record(agent.investigate(case, label))}
        log.add(record)
        yield record


# The plan


def plan_runs(
    steps: Iterable[RunStep],
    llm: str,
    cases: Sequence[str],
    find_label: Callable[[str, LabelKind], Label],
) -> list[PlannedRun]:
    """All runs of one LLM in the right order. A run that is in two steps is planned only once.

    In a step, all runs of a case come right after each other. So if the program stops in the
    middle, the finished cases have all labels, and nothing else has changed between them.
    """
    planned: dict[PlannedRun, None] = {}
    for step in steps:
        if llm not in step.llms:
            continue
        for time, case in itertools.product(range(1, step.times + 1), _spread(cases, step.cases)):
            for agent, kind in itertools.product(step.agents, step.labels):
                planned[PlannedRun(case, agent, find_label(case, kind), time)] = None
    return list(planned)


def left_to_do(
    plan: Iterable[PlannedRun], records: Iterable[Record], setups: Mapping[AgentKind, str]
) -> list[PlannedRun]:
    """The planned runs that are not finished with the present texts and settings."""
    finished = Counter(_key_of_record(one) for one in records if not one["error"])
    return [run for run in plan if finished[_key(run, setups)] < run.time]


def run_plan(
    todo: Iterable[PlannedRun],
    investigate: Callable[[PlannedRun], AgentRun],
    setups: Mapping[AgentKind, str],
    log: RunLog,
    pauses: Sequence[float],
    wait: Callable[[float], None],
) -> Iterator[dict[str, Any]]:
    """Do the planned runs, and save every one at once.

    After a technical problem, wait and repeat the run once. If the next runs fail too, the pauses
    get longer: the LLM may have a limit for each minute, or the internet is gone. After the last
    pause, stop.
    """
    problems = 0  # in a row
    for planned in todo:
        for _ in range(TRIES):
            record = {"setup": setups[planned.agent], **as_record(investigate(planned))}
            log.add(record)
            yield record
            if not record["error"]:
                problems = 0
                break
            if problems >= len(pauses):
                raise NoAnswerError(record["error"])
            wait(pauses[problems])
            problems += 1


def find_first_run(records: Iterable[Record], case: str, setup: str) -> Record | None:
    """The first finished run of the normal agent with a hidden season. Blind first continues it."""
    wanted = (case, AgentKind.NORMAL.value, LabelKind.HIDDEN.value, None, None, setup)
    same = (one for one in records if not one["error"] and _key_of_record(one) == wanted)
    return next(same, None)


# What is finished, and what it costs


def finished_part(
    plan: Iterable[PlannedRun], records: Sequence[Record], setups: Mapping[AgentKind, str]
) -> list[Record]:
    """All runs of one agent and label, if the newest run was the last one that was missing.

    Otherwise nothing. Repeated runs are a part of their own.
    """
    newest = records[-1]
    parts: dict[int, list[PlannedRun]] = {}
    for run in plan:
        if (run.agent, run.label.kind) == (newest["agent"], newest["label"]):
            parts.setdefault(run.time, []).append(run)
    for part in parts.values():
        if left_to_do(part, records[:-1], setups) and not left_to_do(part, records, setups):
            wanted = {_key(run, setups) for run in part}
            return [one for one in records if _key_of_record(one) in wanted]
    return []


def show_progress(
    plan: Sequence[PlannedRun], records: Iterable[Record], setups: Mapping[AgentKind, str]
) -> pd.DataFrame:
    """One row for each agent and label, in the order of the plan.

    `failed` counts the technical problems, also those that were repaired by a second try. Before
    the first run of an agent, nobody knows how long it takes.
    """
    current = [one for one in records if one["setup"] == setups.get(one["agent"])]
    left = Counter((run.agent, run.label.kind) for run in left_to_do(plan, current, setups))
    rows = []
    for (agent, kind), planned in Counter((run.agent, run.label.kind) for run in plan).items():
        own = [one for one in current if (one["agent"], one["label"]) == (agent, kind)]
        seconds = [one["seconds"] for one in own if not one["error"]]
        average = sum(seconds) / len(seconds) if seconds else nan
        rows.append(
            {
                "agent": agent.value,
                "label": kind.value,
                "planned": planned,
                "finished": planned - left[agent, kind],
                "failed": len(own) - len(seconds),
                "seconds per run": average,
                "hours left": left[agent, kind] * average / 3600,
            }
        )
    return pd.DataFrame(rows)


def summarise_runs(records: Sequence[Record]) -> dict[str, float]:
    """What the runs cost, and how many gave an answer. This does not need the truth."""
    count = len(records)
    checks = sum(call["number"] is not None for one in records for call in one["calls"])
    return {
        "runs": count,
        "answered": sum(one["answer"] is not None for one in records),
        "failed": sum(bool(one["error"]) for one in records),
        "checks_per_run": round(checks / count, 2),
        **{
            f"{name}_per_run": round(sum(one[name] for one in records) / count, 2)
            for name in ("replies", "input_tokens", "output_tokens", "seconds")
        },
    }


def _spread(cases: Sequence[str], count: int | None) -> list[str]:
    """`count` cases with equal distances. The list of cases has a random order."""
    if count is None or count >= len(cases):
        return list(cases)
    return [cases[number * len(cases) // count] for number in range(count)]


def _key(run: PlannedRun, setups: Mapping[AgentKind, str]) -> tuple[object, ...]:
    label = run.label
    return run.case, run.agent, label.kind, label.season, label.fact, setups[run.agent]


def _key_of_record(record: Record) -> tuple[object, ...]:
    names = ("case", "agent", "label", "season_shown", "fact_shown", "setup")
    return tuple(record.get(name) for name in names)

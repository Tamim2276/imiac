"""An agent that we did not build, on the same cases: what does it do without our help?

It is a ready-made agent for data (smolagents). It gets the two tables and the same words about the
problem as our normal agent, and writes its own Python code. It does not get our checks, our
measures or our questions.

We added it on 28 December 2026, after we had seen the results of the main cases.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import pandas as pd

from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_steps import AgentSettings, AgentSteps
from whyfail.application.ports import ChatModel
from whyfail.application.score_runs import count_right, first_runs, score_runs
from whyfail.domain.cases import Case
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.diagnosis import DirectAnswer, read_answer
from whyfail.domain.labels import Label

FORM = {"cause": Cause, "faulty_part": FaultyPart, "action": Action}


class OutsideAgent(StrEnum):
    """The names in the logs and in the plan."""

    SMOLAGENTS = "smolagents"


@dataclass(frozen=True)
class OutsideSettings:
    """`task` is what we say. The words in {brackets} are filled in.

    `packages` are the ones that the agent may use. `most_printed` cuts long outputs of its code.
    """

    task: str
    max_steps: int
    most_printed: int
    packages: tuple[str, ...]


def describe_task(
    case: Case, label: Label, chat: ChatModel, texts: AgentSettings, settings: OutsideSettings
) -> tuple[str, str]:
    """The alert, and the whole task. The alert has the same words as for our own agents."""
    steps = AgentSteps(AgentKind.NORMAL, chat, texts, seasons=())
    alert = steps.begin(case, label).run.alert.strip()
    return alert, _fill_in(alert, texts, settings)


def everything_said(texts: AgentSettings, settings: OutsideSettings) -> dict[str, Any]:
    """All our words and limits. If one of them changes, old runs do not count."""
    messages = asdict(texts.texts)
    alerts = ("alert", "shown_season", "hidden_season", "hidden_season_other_words")
    return {
        "task": _fill_in("{alert}", texts, settings),
        "alerts": {name: messages[name] for name in alerts},
        "limits": [settings.max_steps, settings.most_printed, *settings.packages],
    }


def read_outside_answer(value: object) -> DirectAnswer:
    """Read the final answer. Raise a ValueError with advice if something is wrong.

    There are no numbered checks, so there is no evidence.
    """
    if isinstance(value, str):
        value = _read_json(value)
    if not isinstance(value, Mapping):
        raise ValueError(f"the final answer must be a dictionary with the keys {_keys()}")
    return read_answer(DirectAnswer, {**value, "evidence": []})


def count_with_others(
    outside: Iterable[Mapping[str, Any]], own: Iterable[Mapping[str, Any]], truth: pd.DataFrame
) -> pd.DataFrame:
    """Right answers of the outside agent, and of our agents on the same cases, LLMs and labels."""
    outside = first_runs(outside)
    same = {(one["llm"], one["case"], one["label"]) for one in outside if not one["error"]}
    own = [one for one in first_runs(own) if (one["llm"], one["case"], one["label"]) in same]
    counts = count_right(score_runs([*outside, *own], truth))
    columns = ["right_cause", "right_faulty_part", "right_action", "fix_works", "runs"]
    return counts[["llm", "agent", "label", *columns]]


def _fill_in(alert: str, texts: AgentSettings, settings: OutsideSettings) -> str:
    choices = {name: _join(options) for name, options in FORM.items()}
    background = texts.texts.parts["day_6"].strip()
    task = settings.task.strip()
    find_cause = texts.texts.find_cause
    return task.format(background=background, alert=alert, find_cause=find_cause, **choices)


def _read_json(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _join(options: Sequence[str]) -> str:
    return ", ".join(options)


def _keys() -> str:
    return _join([*FORM, "reason"])

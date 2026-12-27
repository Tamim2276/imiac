"""The answers of an agent. Each one is a form, with fixed choices where possible.

An agent fills in one big form, or one small form for every question. The program joins the small
ones into a `Diagnosis`.

The reasons are short texts. We only read them, and never score them. The evidence shows if a right
answer also has the right reason. It has the measures that show the answer best. The normal agent
gives the numbers of its checks, as on Day 6.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar, get_type_hints

from whyfail.domain.causes import (
    Action,
    Cause,
    DataState,
    FaultyPart,
    GameState,
    Verdict,
    find_cause,
)
from whyfail.domain.measures import Measure

MOST_EVIDENCE = 3


@dataclass(frozen=True)
class ClueReport:
    """The answer to a small question about one measure: can its new value happen?

    The LLM first writes down the rule of cricket. Then it finds the right verdict more often.
    """

    rule: str
    reason: str
    verdict: Verdict


@dataclass(frozen=True)
class DataReport:
    """The answer to one question: is the data of period B right?"""

    reason: str
    data: DataState
    faulty_part: FaultyPart
    evidence: tuple[Measure, ...]

    def __post_init__(self) -> None:
        _check_part(self.data, self.faulty_part)


@dataclass(frozen=True)
class GameReport:
    """The answer to one question: is the game in period B still the same?"""

    reason: str
    game: GameState
    evidence: tuple[Measure, ...]


@dataclass(frozen=True)
class ActionReport:
    """The answer to the last question: what must be done about these problems?"""

    reason: str
    action: Action


@dataclass(frozen=True)
class Diagnosis:
    """The final answer: both questions, and what to do."""

    reason: str
    data: DataState
    faulty_part: FaultyPart
    game: GameState
    action: Action
    evidence: tuple[Measure, ...]

    def __post_init__(self) -> None:
        _check_part(self.data, self.faulty_part)

    @property
    def cause(self) -> Cause:
        return find_cause(self.data, self.game)


@dataclass(frozen=True)
class DirectAnswer:
    """The final answer of the normal agent. It names the cause itself."""

    reason: str
    cause: Cause
    faulty_part: FaultyPart
    action: Action
    evidence: tuple[int, ...]


FinalAnswer = Diagnosis | DirectAnswer
Answer = ClueReport | DataReport | GameReport | ActionReport | FinalAnswer
A = TypeVar("A", ClueReport, DataReport, GameReport, ActionReport, Diagnosis, DirectAnswer)


def join_reports(data: DataReport, game: GameReport, action: ActionReport) -> Diagnosis:
    """The final answer of an agent that asked one question after the other."""
    return Diagnosis(
        reason=" ".join(report.reason for report in (data, game, action) if report.reason),
        data=data.data,
        faulty_part=data.faulty_part,
        game=game.game,
        action=action.action,
        evidence=tuple(dict.fromkeys((*data.evidence, *game.evidence))),
    )


def read_answer(form: type[A], arguments: Mapping[str, Any]) -> A:
    """Read what an LLM filled in. Raise a ValueError with advice if something is wrong."""
    values: dict[str, object] = {}
    for name, options in get_type_hints(form).items():
        value = arguments.get(name)
        if options is str:
            values[name] = str(value or "")
        elif name == "evidence":
            values[name] = _read_numbers(value) if form is DirectAnswer else _read_measures(value)
        else:
            values[name] = _choose(options, name, value)
    return form(**values)


def _choose(options: type[StrEnum], name: str, value: object) -> StrEnum:
    if value not in list(options):
        raise ValueError(f"{name} must be one of: {', '.join(options)}. Got: {value!r}")
    return options(value)


def _read_measures(value: object) -> tuple[Measure, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"evidence must be a list of measures. Got: {value!r}")
    if unknown := [one for one in value if one not in list(Measure)]:
        raise ValueError(f"evidence must be names of measures. Got: {unknown[0]!r}")
    measures = tuple(dict.fromkeys(Measure(one) for one in value))  # every measure only once
    if len(measures) > MOST_EVIDENCE:
        raise ValueError(f"evidence can have at most {MOST_EVIDENCE} measures. Choose the best")
    return measures


def _read_numbers(value: object) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"evidence must be a list of check numbers. Got: {value!r}")
    if any(isinstance(n, bool) or not isinstance(n, int | float) or n != int(n) for n in value):
        raise ValueError(f"evidence must contain whole numbers only. Got: {value!r}")
    return tuple(int(n) for n in value)


def _check_part(data: DataState, part: FaultyPart) -> None:
    if (data is DataState.WRONG) != (part is not FaultyPart.NONE):
        raise ValueError("choose a faulty_part if the data is wrong, and none if it is right")

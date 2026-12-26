"""The final answer of an agent."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

from whyfail.domain.causes import Action, Cause, FaultyPart

E = TypeVar("E", bound=StrEnum)


@dataclass(frozen=True)
class Diagnosis:
    """Cause, faulty part, action, and the numbers of the checks that support them.

    `reason` is one sentence in free words. We only read it, and never score it.
    """

    cause: Cause
    faulty_part: FaultyPart
    action: Action
    evidence: tuple[int, ...]
    reason: str = ""

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]) -> Diagnosis:
        """Read the arguments of a `submit_answer` call. Raise ValueError if one is wrong."""
        return cls(
            cause=_choice(Cause, arguments, "cause"),
            faulty_part=_choice(FaultyPart, arguments, "faulty_part"),
            action=_choice(Action, arguments, "action"),
            evidence=_check_numbers(arguments.get("evidence")),
            reason=str(arguments.get("reason") or ""),
        )


def _choice(options: type[E], arguments: Mapping[str, Any], name: str) -> E:
    value = arguments.get(name)
    try:
        return options(value)
    except ValueError:
        allowed = ", ".join(options)
        raise ValueError(f"{name} must be one of: {allowed}. Got: {value!r}") from None


def _check_numbers(value: object) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"evidence must be a list of check numbers. Got: {value!r}")
    if any(isinstance(n, bool) or not isinstance(n, int | float) or n != int(n) for n in value):
        raise ValueError(f"evidence must contain whole numbers only. Got: {value!r}")
    return tuple(int(n) for n in value)

"""Interfaces between the steps of the study and the outside world."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class ChatError(Exception):
    """The LLM could not be reached, or it did not reply."""


@dataclass(frozen=True)
class FunctionSpec:
    """A function that the LLM may call. `parameters` is a JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class FunctionCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class FunctionResult:
    call_id: str
    name: str
    content: str


@dataclass(frozen=True)
class Reply:
    """What the LLM sent back: function calls, text, or both."""

    calls: tuple[FunctionCall, ...] = ()
    text: str = ""


@dataclass(frozen=True)
class RunStats:
    """What a session cost. `seconds` is the time spent waiting for the LLM."""

    replies: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: RunStats) -> RunStats:
        return RunStats(
            replies=self.replies + other.replies,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            seconds=self.seconds + other.seconds,
        )


class ChatModel(Protocol):
    """An LLM. One session handles one case, so one case never influences the next."""

    name: str

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        """Open a new, empty session."""

    def send(self, message: str) -> Reply:
        """Send a message and wait for the reply."""

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        """Send the results of function calls and wait for the reply."""

    def close(self) -> RunStats:
        """End the session. This must also work after an error."""

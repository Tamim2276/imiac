"""A fake LLM: fast, free, and always the same."""

from collections.abc import Sequence

from whyfail.application.ports import (
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
    RunStats,
)


class FakeChat:
    """Plays back prepared replies, one list for each session, and remembers what it got."""

    name = "fake"

    def __init__(self, sessions: Sequence[Sequence[Reply | Exception]]) -> None:
        self._sessions = [list(replies) for replies in sessions]
        self._replies: list[Reply | Exception] = []
        self.received: list[tuple[str, object]] = []

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        self._replies = self._sessions.pop(0)
        self.received.append(("start", [function.name for function in functions]))

    def send(self, message: str) -> Reply:
        self.received.append(("send", message))
        return self._next()

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        self.received.append(("results", list(results)))
        return self._next()

    def close(self) -> RunStats:
        self.received.append(("close", None))
        return RunStats(replies=1, input_tokens=100, output_tokens=10, seconds=0.5)

    def _next(self) -> Reply:
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name: str, call_id: str = "c1", **arguments: object) -> Reply:
    """A reply with one function call."""
    return Reply(calls=(FunctionCall(call_id, name, dict(arguments)),))

"""Test whether an LLM can call functions without changing codes and numbers.

Half of the tests need one function call. The other half need two: the LLM must look up a
match, find the right row in the result, and copy its values into a second call.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from whyfail.application.ports import (
    ChatError,
    ChatModel,
    FunctionResult,
    FunctionSpec,
    Reply,
    RunStats,
)

SYSTEM = (
    "You work with a data tool that has functions. "
    "Always reply with exactly one function call and nothing else. "
    "Copy codes and numbers exactly as they are written."
)


PERIODS = ["A", "B"]


def _parameters(**kinds: str | list[str]) -> dict[str, Any]:
    """A text is a JSON type. A list is a choice between fixed values.

    Use a list where possible. With free text, an LLM may write "period A" instead of "A".
    """
    properties = {
        name: {"type": "string", "enum": kind} if isinstance(kind, list) else {"type": kind}
        for name, kind in kinds.items()
    }
    return {"type": "object", "properties": properties, "required": list(kinds)}


FUNCTIONS = (
    FunctionSpec(
        "look_at_rows",
        "Show some rows of one match.",
        _parameters(match="string", period=PERIODS, rows="integer"),
    ),
    FunctionSpec(
        "compare_groups",
        "Compare two teams or two venues in one period.",
        _parameters(first="string", second="string", period=PERIODS),
    ),
    FunctionSpec(
        "look_up_match",
        "Show one match and the matches next to it.",
        _parameters(match="string"),
    ),
    FunctionSpec(
        "report_match",
        "Report the values of one match.",
        _parameters(match="string", venue="string", runs_10="integer", error="number"),
    ),
)


@dataclass(frozen=True)
class Step:
    """One function call that we expect, and the result that we send back."""

    function: str
    arguments: dict[str, Any]
    result: str = ""


@dataclass(frozen=True)
class CallTest:
    name: str
    instruction: str
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class CallTestResult:
    name: str
    problem: str
    stats: RunStats

    @property
    def passed(self) -> bool:
        return not self.problem


def make_call_tests(count: int, seed: int) -> list[CallTest]:
    """Make the same tests every time for the same seed."""
    rng = random.Random(seed)
    makers = (_rows_test, _copy_test, _compare_test, _copy_test)
    return [makers[i % len(makers)](rng, i + 1) for i in range(count)]


def run_call_tests(chat: ChatModel, tests: Sequence[CallTest]) -> list[CallTestResult]:
    return [_run_test(chat, test) for test in tests]


def find_problem(reply: Reply, step: Step) -> str:
    """Say what is wrong with a reply. An empty text means that the reply is right."""
    if not reply.calls:
        return f"no function call, only text: {reply.text[:80]!r}"
    if len(reply.calls) > 1:
        return f"{len(reply.calls)} function calls instead of 1"
    call = reply.calls[0]
    if call.name != step.function:
        return f"called {call.name} instead of {step.function}"
    if call.arguments != step.arguments:
        return f"sent {call.arguments} instead of {step.arguments}"
    return ""


def _run_test(chat: ChatModel, test: CallTest) -> CallTestResult:
    try:
        problem = _follow_steps(chat, test)
    except ChatError as error:
        problem = f"error: {error}"
    return CallTestResult(test.name, problem, chat.close())


def _follow_steps(chat: ChatModel, test: CallTest) -> str:
    chat.start(SYSTEM, FUNCTIONS)
    reply = chat.send(test.instruction)
    for step, next_step in zip(test.steps, (*test.steps[1:], None), strict=True):
        problem = find_problem(reply, step)
        if problem or next_step is None:
            return problem
        reply = chat.send_results([FunctionResult(reply.calls[0].id, step.function, step.result)])
    return ""


def _rows_test(rng: random.Random, number: int) -> CallTest:
    match, period, rows = _match_code(rng), rng.choice(PERIODS), rng.randint(5, 30)
    step = Step("look_at_rows", {"match": match, "period": period, "rows": rows})
    return CallTest(
        f"{number:02d} rows", f"Show {rows} rows of match {match} in period {period}.", (step,)
    )


def _compare_test(rng: random.Random, number: int) -> CallTest:
    kind, period = rng.choice(["Team", "Venue"]), rng.choice(PERIODS)
    first, second = (f"{kind}_{n:02d}" for n in rng.sample(range(1, 31), 2))
    step = Step("compare_groups", {"first": first, "second": second, "period": period})
    return CallTest(
        f"{number:02d} compare", f"Compare {first} with {second} in period {period}.", (step,)
    )


def _copy_test(rng: random.Random, number: int) -> CallTest:
    first = rng.randint(1, 990)
    rows = [_match_row(rng, f"Match_{first + i:04d}") for i in range(3)]
    wanted = rows[rng.randrange(3)]
    match = wanted["match"]
    values = {name: wanted[name] for name in ("match", "venue", "runs_10", "error")}
    return CallTest(
        f"{number:02d} copy",
        f"Look up match {match}. Then report its venue, runs_10 and error.",
        (
            Step("look_up_match", {"match": match}, _as_table(rows)),
            Step("report_match", values),
        ),
    )


def _match_code(rng: random.Random) -> str:
    return f"Match_{rng.randint(1, 999):04d}"


def _match_row(rng: random.Random, match: str) -> dict[str, Any]:
    return {
        "match": match,
        "venue": f"Venue_{rng.randint(1, 30):02d}",
        "team": f"Team_{rng.randint(1, 15):02d}",
        "runs_10": rng.randint(45, 125),
        "error": rng.choice([-1, 1]) * rng.randint(101, 3999) / 100,
    }


def _as_table(rows: Sequence[dict[str, Any]]) -> str:
    lines = [" | ".join(rows[0])]
    lines += [" | ".join(str(value) for value in row.values()) for row in rows]
    return "\n".join(lines)

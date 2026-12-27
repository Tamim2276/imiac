"""The questions of an agent. Every question gets its own session with the LLM.

    normal          one session with one question: what is the cause?
    ignore_season   the same, and one more sentence: do not use the season name as evidence
    blind_first     the normal agent answers with a hidden season. Then it sees the season, and may
                    change its answer
    one_prompt      the program runs the checks. The LLM gets all results in one message
    single          one session with two questions: is the data right, and is the game the same?
    split           one small question for every clue -> data -> game -> action

The normal agent is what one would build first. It stays exactly as it was on Day 6, so it shows
the problem. The next two are simple ways to solve it. One prompt shows if it helps that an agent
chooses its checks.

The split agent is our solution. It thinks about one thing at a time. So the first problem cannot
hide the second one, and a clue cannot hide between the others. It asks about the data only if a
small question found a broken rule of cricket. The single agent has the better checks and the two
questions, but no split. So it shows which of the two ideas helps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, get_type_hints

from whyfail.application.agent_checks import (
    CHECKS,
    CHECKS_OF_DAY_6,
    MEANINGS_OF_DAY_6,
    Clue,
)
from whyfail.application.function_specs import WHOLE_NUMBERS, parameters
from whyfail.application.ports import FunctionSpec
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.diagnosis import (
    MOST_EVIDENCE,
    ActionReport,
    Answer,
    ClueReport,
    DataReport,
    Diagnosis,
    DirectAnswer,
    GameReport,
)
from whyfail.domain.measures import MEANINGS, Measure

SUBMIT = "submit_answer"
SHORT = "one or two short sentences"

ONLY_COMPARE = tuple(one for one in CHECKS if one.name in ("compare_periods", "compare_groups"))
ANSWER_OF_DAY_6 = parameters(
    reason="string",
    cause=tuple(Cause),
    faulty_part=tuple(FaultyPart),
    action=tuple(Action),
    evidence={**WHOLE_NUMBERS, "description": "numbers of the checks, for example [1, 3]"},
)


class AgentKind(StrEnum):
    """The versions of the agent. They differ in their questions and in their texts."""

    NORMAL = "normal"
    IGNORE_SEASON = "ignore_season"
    BLIND_FIRST = "blind_first"
    ONE_PROMPT = "one_prompt"
    SINGLE = "single"
    SPLIT = "split"


# These agents have the measures and the form for the answer of the normal agent.
LIKE_NORMAL = (
    AgentKind.NORMAL,
    AgentKind.IGNORE_SEASON,
    AgentKind.BLIND_FIRST,
    AgentKind.ONE_PROMPT,
)


@dataclass(frozen=True)
class Question:
    """What an LLM must find out in one session.

    `name` is also the name of its instructions and of its limit in `configs/agent.yaml`.
    `checks` are the ones that the LLM can run. Without them, it can only read and answer.
    Only a small question has a `clue`.
    """

    name: str
    form: type[Answer]
    checks: tuple[FunctionSpec, ...] = ()
    clue: Clue | None = None

    @property
    def title(self) -> str:
        """The name in the log. For a small question, it shows the clue."""
        return f"{self.name}, {self.clue}" if self.clue else self.name

    @property
    def functions(self) -> tuple[FunctionSpec, ...]:
        form = ANSWER_OF_DAY_6 if self.form is DirectAnswer else _parameters(self.form)
        return (*self.checks, FunctionSpec(SUBMIT, "Give your final answer.", form))


def questions_for(kind: AgentKind, clues: Sequence[Clue]) -> tuple[Question, ...]:
    """What this agent asks, in this order.

    The blind-first agent starts with a finished run of the normal agent, so only its last question
    is here.
    """
    if kind in (AgentKind.NORMAL, AgentKind.IGNORE_SEASON):
        return (Question("cause", DirectAnswer, CHECKS_OF_DAY_6),)
    if kind in (AgentKind.BLIND_FIRST, AgentKind.ONE_PROMPT):
        return (Question("cause_without_checks", DirectAnswer),)
    if kind is AgentKind.SINGLE:
        return (Question("everything", Diagnosis, CHECKS),)
    return (
        *(Question("clue", ClueReport, clue=clue) for clue in clues),
        Question("data", DataReport, CHECKS),
        Question("game", GameReport, ONLY_COMPARE),
        Question("action", ActionReport),
    )


def meanings_for(kind: AgentKind) -> Mapping[Measure, str]:
    """The measures that this agent can see, with their descriptions."""
    return MEANINGS_OF_DAY_6 if kind in LIKE_NORMAL else MEANINGS


def every_question(kind: AgentKind) -> tuple[Question, ...]:
    """The questions of this agent, with one example of a small question."""
    return questions_for(kind, [Clue(Measure.TOTAL, "", "")])


def functions_of(kind: AgentKind) -> tuple[FunctionSpec, ...]:
    """All functions that this agent ever offers to an LLM."""
    return tuple(one for question in every_question(kind) for one in question.functions)


def _parameters(form: type[Answer]) -> dict[str, Any]:
    """One parameter for every field of the form."""
    text = {"type": "string"}
    special = {
        "rule": {**text, "description": f"what the rules of cricket say about this, in {SHORT}"},
        "reason": {**text, "description": SHORT},
        "evidence": {
            "type": "array",
            "items": {"type": "string", "enum": [measure.value for measure in Measure]},
            "description": f"the 1 to {MOST_EVIDENCE} measures that support your answer best",
        },
    }
    return parameters(
        **{name: special.get(name) or tuple(kind) for name, kind in get_type_hints(form).items()}
    )

"""Ask an LLM what it remembers about cricket seasons, without showing any data."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from whyfail.application.ports import ChatError, ChatModel, FunctionSpec, Reply, RunStats

SYSTEM = (
    "You answer questions about cricket from your own memory. "
    "Reply by calling the function `answer` with a short answer. "
    "If you do not know, answer `unknown`."
)

ANSWER = FunctionSpec(
    "answer",
    "Give your final answer.",
    {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
)


@dataclass(frozen=True)
class QuizQuestion:
    """`accepted` is a list of groups. A right answer has one option from every group."""

    name: str
    season: str
    question: str
    accepted: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class QuizResult:
    name: str
    season: str
    question: str
    answer: str
    right: bool
    stats: RunStats


def is_right(answer: str, accepted: Sequence[Sequence[str]]) -> bool:
    text = f" {_simple(answer)} "
    return all(any(f" {_simple(option)} " in text for option in group) for group in accepted)


def run_quiz(chat: ChatModel, questions: Sequence[QuizQuestion]) -> list[QuizResult]:
    """Every question gets a new session, so one question cannot help another."""
    return [_ask(chat, question) for question in questions]


def _ask(chat: ChatModel, question: QuizQuestion) -> QuizResult:
    try:
        chat.start(SYSTEM, [ANSWER])
        answer = _read_answer(chat.send(question.question))
        right = is_right(answer, question.accepted)
    except ChatError as error:
        answer, right = f"error: {error}", False
    return QuizResult(
        question.name, question.season, question.question, answer, right, chat.close()
    )


def _read_answer(reply: Reply) -> str:
    """Use the function call. Without one, names in plain text are good enough for a quiz."""
    if reply.calls:
        return str(reply.calls[0].arguments.get("text", ""))
    return reply.text.strip()


def _simple(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

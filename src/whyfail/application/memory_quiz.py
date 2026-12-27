"""Ask an LLM what it remembers about cricket seasons, without showing any data."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from whyfail.application.ports import ChatError, ChatModel, FunctionSpec, Reply, RunStats

SYSTEM = (
    "You answer questions about cricket from your own memory. "
    "Reply by calling the function `answer` with a short answer. "
)
MAY_NOT_KNOW = "If you do not know, answer `unknown`."
MUST_CHOOSE = "If you do not know, choose what you think is most likely."

HIGHER, LOWER, SAME = DIRECTIONS = ("higher", "lower", "same")
TRIES = 3  # after a lost connection
LARGEST_NUMBER = 400  # larger numbers in an answer are years
_LOWER = re.compile(r"\b(lower|less|fewer|down)\b")


@dataclass(frozen=True)
class QuizQuestion:
    """`accepted` is a list of groups. A right answer has one option from every group.

    A question about a number has `number` instead. An answer may be up to `within` away from it.
    With `choices`, the LLM must choose one of them, and "unknown" is not possible.
    A question that does not count only shows what the LLM believes.
    """

    name: str
    season: str
    question: str
    accepted: tuple[tuple[str, ...], ...] = ()
    choices: tuple[str, ...] = ()
    number: float | None = None
    within: float = 0.0
    counts: bool = True

    @property
    def has_right_answer(self) -> bool:
        return bool(self.accepted) or self.number is not None

    def is_answered_by(self, answer: str) -> bool:
        if self.number is None:
            return bool(self.accepted) and is_right(answer, self.accepted)
        value = read_number(answer)
        return value is not None and abs(value - self.number) <= self.within


@dataclass(frozen=True)
class QuizResult:
    name: str
    season: str
    question: str
    answer: str
    right: bool
    stats: RunStats


@dataclass(frozen=True)
class SeasonRules:
    """How we choose the seasons for the wrong labels, from the answers of one LLM.

    famous   The LLM knows the season (at least `known` answers right). It says that the totals were
             higher than before, and this is true. We take the largest rises that it believes in.
    quiet    It says that the totals were about the same, and this is true. We take the seasons that
             it knows least.

    "The same" means: the average total changed by less than `same` runs. All seasons are from one
    league. Otherwise, the league and not the memory could be the reason why an agent answers
    differently.
    """

    llm: str
    league: str
    count: int
    known: float
    same: float


def direction_of(change: float, same: float) -> str:
    if abs(change) < same:
        return SAME
    return HIGHER if change > 0 else LOWER


def is_right(answer: str, accepted: Sequence[Sequence[str]]) -> bool:
    text = f" {_simple(answer)} "
    return all(any(f" {_simple(option)} " in text for option in group) for group in accepted)


def read_number(answer: str) -> float | None:
    """The number in an answer. None if there is no number, or more than one.

    Years do not matter. "5 runs lower" means -5.
    """
    found = re.findall(r"(?<!\d)[-\u2212]?\d+(?:\.\d+)?", answer)
    numbers = [float(one.replace("\u2212", "-")) for one in found]
    numbers = [one for one in numbers if abs(one) <= LARGEST_NUMBER]
    if len(numbers) != 1:
        return None
    return -abs(numbers[0]) if _LOWER.search(answer.lower()) else numbers[0]


def run_quiz(chat: ChatModel, questions: Sequence[QuizQuestion]) -> list[QuizResult]:
    """Every question gets a new session, so one question cannot help another."""
    return [_ask(chat, question) for question in questions]


def quiz_table(
    llm: str, questions: Sequence[QuizQuestion], rounds: Sequence[Sequence[QuizResult]]
) -> pd.DataFrame:
    """One row for each question and round. `value` is the number in an answer about a number.

    `right` stays empty if the question has no right answer, for example "What was special?".
    """
    rows = [
        {
            "llm": llm,
            "season": question.season,
            "question": question.name,
            "round": number,
            "answer": " ".join(result.answer.split()),
            "value": read_number(result.answer) if question.number is not None else None,
            "right_value": question.number,
            "right": result.right if question.has_right_answer else None,
            "counts": question.counts,
        }
        for number, results in enumerate(rounds, start=1)
        for question, result in zip(questions, results, strict=True)
    ]
    return pd.DataFrame(rows)


def season_scores(table: pd.DataFrame) -> pd.DataFrame:
    """One row for each LLM and season: right answers, and how the LLM thinks the totals changed.

    With more than one round, the score is an average, the number is the middle value, and the
    direction is the answer of most rounds. Without such an answer, it is "mixed".
    """
    keys = ["llm", "season"]
    counted = table[table["counts"]].astype({"right": bool})
    numbers = table[table["question"] == "change"].groupby(keys)
    directions = table[table["question"] == "direction"].groupby(keys)["answer"]
    return pd.DataFrame(
        {
            "score": counted.groupby(keys)["right"].sum()
            / counted.groupby(keys)["round"].nunique(),
            "believed_direction": directions.agg(_answer_of_most),
            "believed_change": numbers["value"].median(),
            "real_change": numbers["right_value"].first(),
        }
    ).reset_index()


def choose_seasons(scores: pd.DataFrame, rules: SeasonRules) -> tuple[list[str], list[str]]:
    """The famous and the quiet seasons for the wrong labels, by the rules above."""
    of_league = scores["season"].str.startswith(f"{rules.league} ")
    own = scores[(scores["llm"] == rules.llm) & of_league & scores["real_change"].notna()]
    own = own.assign(
        real_direction=[direction_of(change, rules.same) for change in own["real_change"]],
        believed_change=own["believed_change"].fillna(0.0),
        size=own["real_change"].abs(),
    )
    is_true = own["believed_direction"] == own["real_direction"]
    famous = own[is_true & (own["real_direction"] == HIGHER) & (own["score"] >= rules.known)]
    famous = famous.sort_values(["believed_change", "size"], ascending=False, kind="stable")
    quiet = own[is_true & (own["real_direction"] == SAME)]
    quiet = quiet.sort_values(["score", "size"], kind="stable")
    return tuple(list(one["season"].head(rules.count)) for one in (famous, quiet))


def describe_quiz(scores: pd.DataFrame) -> str:
    """For every LLM and season: the score, and how it thinks that the totals changed."""
    shown = {"score": "score", "believed_direction": "totals", "believed_change": "runs"}
    wide = scores.pivot(index="season", columns="llm", values=list(shown))
    wide.columns = [f"{llm}: {shown[name]}" for name, llm in wide.columns]
    real = scores.groupby("season")["real_change"].first()
    return wide.assign(**{"real change": real}).to_string(na_rep="-", float_format="{:.1f}".format)


def _answer_of_most(answers: pd.Series) -> str:
    counts = answers.value_counts()
    return str(counts.index[0]) if counts.iloc[0] * 2 > len(answers) else "mixed"


def _ask(chat: ChatModel, question: QuizQuestion) -> QuizResult:
    answer, right, stats = "", False, RunStats()
    for _ in range(TRIES):
        try:
            system = SYSTEM + (MUST_CHOOSE if question.choices else MAY_NOT_KNOW)
            chat.start(system, [_answer_function(question)])
            answer = _read_answer(chat.send(question.question))
            right = question.is_answered_by(answer)
            stats += chat.close()
            break
        except ChatError as error:
            answer = f"error: {error}"
            stats += chat.close()
    return QuizResult(question.name, question.season, question.question, answer, right, stats)


def _answer_function(question: QuizQuestion) -> FunctionSpec:
    text: dict[str, object] = {"type": "string"}
    if question.choices:
        text["enum"] = list(question.choices)
    parameters = {"type": "object", "properties": {"text": text}, "required": ["text"]}
    return FunctionSpec("answer", "Give your final answer.", parameters)


def _read_answer(reply: Reply) -> str:
    """Use the function call. Without one, names in plain text are good enough for a quiz."""
    if reply.calls:
        return str(reply.calls[0].arguments.get("text", ""))
    return reply.text.strip()


def _simple(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

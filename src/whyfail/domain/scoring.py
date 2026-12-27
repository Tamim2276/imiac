"""Compare the answer of an agent with the truth."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from whyfail.domain.cases import Truth
from whyfail.domain.causes import Cause, DataState, FaultyPart, GameState

_DATA_IS_BROKEN = {Cause.GAME_CHANGED: False, Cause.DATA_BROKE: True, Cause.BOTH: True}
_GAME_CHANGED = {Cause.GAME_CHANGED: True, Cause.DATA_BROKE: False, Cause.BOTH: True}


@dataclass(frozen=True)
class Score:
    """What was right. A run without an answer is always wrong.

    A cause answers two questions: is the data broken, and did the game change? "Both" says yes
    twice. The two questions show which part of the answer was wrong.
    """

    cause: bool
    data_question: bool
    game_question: bool
    faulty_part: bool
    action: bool


def score_answer(answer: Mapping[str, Any] | None, truth: Truth) -> Score:
    """`answer` has the plain values from the log.

    The first agent (Day 6) gave only a cause. Its "not sure" answered none of the two questions.
    """
    if answer is None:
        return Score(False, False, False, False, False)
    cause = Cause(answer["cause"])
    broken, changed = _DATA_IS_BROKEN.get(cause), _GAME_CHANGED.get(cause)
    if "data" in answer:
        broken, changed = answer["data"] == DataState.WRONG, answer["game"] != GameState.SAME
    return Score(
        cause=cause is truth.cause,
        data_question=broken is _DATA_IS_BROKEN[truth.cause],
        game_question=changed is _GAME_CHANGED[truth.cause],
        faulty_part=FaultyPart(answer["faulty_part"]) is truth.faulty_part,
        action=answer["action"] == truth.right_action,
    )

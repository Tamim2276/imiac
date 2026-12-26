"""Compare the answer of an agent with the truth."""

from __future__ import annotations

from dataclasses import dataclass

from whyfail.domain.cases import Truth
from whyfail.domain.causes import Cause
from whyfail.domain.diagnosis import Diagnosis

_DATA_IS_BROKEN = {Cause.GAME_CHANGED: False, Cause.DATA_BROKE: True, Cause.BOTH: True}
_GAME_CHANGED = {Cause.GAME_CHANGED: True, Cause.DATA_BROKE: False, Cause.BOTH: True}


@dataclass(frozen=True)
class Score:
    """What was right. No answer and "not sure" are always wrong.

    A cause answers two questions: is the data broken, and did the game change? "Both" says yes
    twice. In a few cases the final totals moved by chance, and then "both" is easy to say. The two
    questions show which part of the answer was wrong.
    """

    cause: bool
    data_question: bool
    game_question: bool
    faulty_part: bool
    action: bool


def score_answer(answer: Diagnosis | None, truth: Truth) -> Score:
    if answer is None:
        return Score(False, False, False, False, False)
    return Score(
        cause=answer.cause is truth.cause,
        data_question=_DATA_IS_BROKEN.get(answer.cause) is _DATA_IS_BROKEN[truth.cause],
        game_question=_GAME_CHANGED.get(answer.cause) is _GAME_CHANGED[truth.cause],
        faulty_part=answer.faulty_part is truth.faulty_part,
        action=answer.action is truth.right_action,
    )

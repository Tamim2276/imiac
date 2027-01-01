"""Run the checks that an LLM has written, in the closed box (`tools/python_box`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pandas as pd

from whyfail.adapters.python_box import CodeStoppedError, PythonBox
from whyfail.application.write_rules import Counts, Rule

_MOST_ERROR_LETTERS = 600
# Every match gets its own copy of its balls, so a rule cannot change the data for the next one.
# The function of the last rule is removed first. Otherwise, a rule without a function would use it.
_CALL = """import numpy as np; import pandas as pd; globals().pop("count", None)
{code}

_balls = {{name: part.drop(columns="match").reset_index(drop=True)
          for name, part in balls.groupby("match", sort=False)}}
final_answer([float(count(dict(row), _balls[row["match"]])) for row in innings.to_dict("records")])
"""


class BoxRuleRunner:
    """Opens a new box for every set of matches."""

    def __init__(self, make_box: Callable[[], PythonBox]) -> None:
        self._make_box = make_box

    def count(self, rules: Sequence[Rule], innings: pd.DataFrame, balls: pd.DataFrame) -> Counts:
        found: dict[str, list[float]] = {}
        errors: dict[str, str] = {}
        box = self._make_box()
        try:
            box.open({"innings": innings, "balls": balls})
            for rule in rules:
                try:
                    found[rule.name] = _count_one(box, rule, len(innings))
                except (ValueError, CodeStoppedError) as error:
                    errors[rule.name] = str(error)[-_MOST_ERROR_LETTERS:]
        finally:
            box.close()
        return Counts(pd.DataFrame(found, index=pd.Index(innings["match"], name="match")), errors)


def _count_one(box: PythonBox, rule: Rule, matches: int) -> list[float]:
    reply = box.run(_CALL.format(code=rule.code))
    if reply.error:
        raise ValueError(reply.error)
    values = reply.output
    if not reply.final or not isinstance(values, list) or len(values) != matches:
        raise ValueError("the code ended too early. It must only define count(match, balls)")
    if any(value is None or math.isnan(value) or value < 0 for value in values):
        raise ValueError("count must return a number that is 0 or larger, for every match")
    return values

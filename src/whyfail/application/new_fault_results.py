"""Stage 2, day 4: two more tables for the cases with new faults. Agents never use this file.

The other tables are the same as for the main cases (`make_results`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any

import pandas as pd

from whyfail.application.score_runs import first_runs, score_runs
from whyfail.domain.causes import Cause
from whyfail.domain.labels import LabelKind

_ONE_SET = ["llm", "agent"]


def right_by_fault(scores: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Right causes and right faulty parts for every new fault."""
    own = scores.merge(truth[["case", "bug"]], on="case")
    found = own.groupby(["bug", *_ONE_SET])
    table = found[["right_cause", "right_faulty_part"]].sum().astype(int)
    return table.assign(runs=found.size()).reset_index()


def right_on_real_changes(
    parts: Iterable[tuple[Iterable[Mapping[str, Any]], pd.DataFrame]], cases: Collection[str]
) -> pd.DataFrame:
    """Only the game has changed. Who says so, and who sees an error that is not there?

    `parts` has the runs and the truth of every test. Only runs with a hidden season count.
    """
    tables = []
    for records, truth in parts:
        hidden = [
            one for one in records if one["label"] == LabelKind.HIDDEN and one["case"] in cases
        ]
        tables.append(score_runs(first_runs(hidden), truth))
    scores = pd.concat(tables, ignore_index=True)
    if not (scores["truth"] == Cause.GAME_CHANGED).all():
        raise ValueError("in some of these cases, the data is wrong too")
    sees_error = scores["answer"].isin([Cause.DATA_BROKE, Cause.BOTH])
    found = scores.assign(sees_an_error=sees_error, runs=1).groupby(_ONE_SET)
    return found[["right_cause", "sees_an_error", "runs"]].sum().astype(int).reset_index()

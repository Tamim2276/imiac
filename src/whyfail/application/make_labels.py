"""Which season does an agent see for every case?

    true          the real season
    famous_wrong  another season, that Gemini knows well and remembers for higher totals
    quiet_wrong   another season, that Gemini connects with no change

This step needs the true seasons, so it runs before the agents. An agent run reads only the
finished list, and it never says what is wrong in a case.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from whyfail.domain.labels import Label, LabelKind

_SAME_KIND_OF_CASE = ["cause", "faulty_part"]


@dataclass(frozen=True)
class WrongSeasons:
    """The seasons for the wrong labels, and one true sentence about every famous one."""

    famous: tuple[str, ...]
    quiet: tuple[str, ...]
    facts: Mapping[str, str]

    def __post_init__(self) -> None:
        if set(self.famous) & set(self.quiet):
            raise ValueError("a season cannot be famous and quiet")
        if set(self.facts) != set(self.famous):
            raise ValueError("every famous season needs a fact, and no other season")
        if min(len(set(self.famous)), len(set(self.quiet))) < 2:
            raise ValueError("a case cannot get its own season, so there must be at least two")


def make_labels(truth: pd.DataFrame, seasons: WrongSeasons) -> pd.DataFrame:
    """One row for every case and every label that shows a season."""
    cases = truth.set_index("case")
    famous, quiet = deal(cases, seasons.famous), deal(cases, seasons.quiet)
    shown = {
        LabelKind.TRUE: cases["season"],
        LabelKind.FAMOUS_WRONG: famous,
        LabelKind.QUIET_WRONG: quiet,
        LabelKind.FAMOUS_WRONG_WITH_FACT: famous,
    }
    table = pd.concat(
        [
            pd.DataFrame({"case": cases.index, "label": kind.value, "season": names.to_numpy()})
            for kind, names in shown.items()
        ]
    )
    with_fact = table["label"] == LabelKind.FAMOUS_WRONG_WITH_FACT
    table["fact"] = table["season"].map(seasons.facts).where(with_fact, "")
    return table.sort_values("case", kind="stable", ignore_index=True)


def deal(cases: pd.DataFrame, seasons: Sequence[str]) -> pd.Series:
    """Give every case one of these seasons, but never its own.

    Every kind of case gets every season about equally often. Otherwise, one season could look
    dangerous only because its cases are difficult.
    """
    dealt: dict[str, str] = {}
    in_all: Counter[str] = Counter()
    sets = cases.index.str.rsplit("_", n=1).str[0]
    for _, group in cases.groupby([sets, *_SAME_KIND_OF_CASE], sort=True):
        in_group: Counter[str] = Counter()
        for case, own in group["season"].items():
            possible = [season for season in seasons if season != own]
            season = min(possible, key=lambda one: (in_group[one], in_all[one]))
            in_group[season] += 1
            in_all[season] += 1
            dealt[case] = season
    return pd.Series(dealt).loc[cases.index]


def find_label(table: pd.DataFrame, case: str, kind: LabelKind) -> Label:
    """The label of one case. A hidden one is the same for all cases, so it is not in the list."""
    if kind in (LabelKind.HIDDEN, LabelKind.HIDDEN_OTHER_WORDS):
        return Label(kind)
    rows = table[(table["case"] == case) & (table["label"] == kind)]
    if rows.empty:
        raise ValueError(f"{case} has no label {kind}. Make the list with: uv run dvc repro")
    row = rows.iloc[0]
    return Label(kind, row["season"], row["fact"] or None)

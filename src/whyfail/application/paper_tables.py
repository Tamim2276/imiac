"""The tables of the paper: a small choice from the tables in `results/tables`.

Nothing is calculated again here. A `|` in the name of a column splits it into two header lines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from whyfail.application.agent_questions import AgentKind
from whyfail.application.make_results import ALL_CASES, MAIN_OUTCOME, ResultSettings
from whyfail.domain.labels import LabelKind

MAIN, SECOND = "main", "second"
Tables = Mapping[str, pd.DataFrame]


@dataclass(frozen=True)
class EffectRow:
    """One row of the table with the comparisons."""

    test: str
    row: str
    comparison: str


@dataclass(frozen=True)
class PaperSettings:
    """The names in the paper, in the order of the tables."""

    llms: dict[str, str]
    agents: dict[str, str]
    labels: dict[str, str]
    effects: tuple[EffectRow, ...]
    after_the_results: ResultSettings


def make_paper_tables(
    answers: Tables,
    comparisons: Tables,
    wrong: pd.DataFrame,
    labels: pd.DataFrame,
    settings: PaperSettings,
) -> dict[str, pd.DataFrame]:
    """`answers` and `comparisons` have one table for each test."""
    return {
        "right_causes": right_causes(answers, settings),
        "details": details(answers[MAIN], settings),
        "effects": effects(comparisons, settings),
        "wrong_answers": wrong_answers(wrong, settings),
        "case_groups": case_groups(labels, settings),
    }


def right_causes(answers: Tables, settings: PaperSettings) -> pd.DataFrame:
    """How often was the cause right, for every season label?"""
    rows = []
    for test, table in answers.items():
        for agent, name in settings.agents.items():
            own = table[(table["agent"] == agent) & table["label"].isin(settings.labels)]
            if own.empty:
                continue
            row: dict[str, object] = {"Test": f"{test} ({_only(own['runs'])})", "Agent": name}
            for (llm, llm_name), (label, label_name) in _pairs(settings.llms, settings.labels):
                one = own[(own["llm"] == llm) & (own["label"] == label)]
                row[f"{llm_name}|{label_name}"] = _only(one["right_cause"])
            rows.append(row)
    return pd.DataFrame(rows)


def details(answers: pd.DataFrame, settings: PaperSettings) -> pd.DataFrame:
    """With a hidden season: every true cause alone, the two questions, and the other answers.

    "The data broke" is right in most cases, so an agent that always says it looks good in the sum.
    """
    columns = {
        "Cause|data broke": ("data_broke_right", "data_broke_runs"),
        "Cause|game changed": ("game_changed_right", "game_changed_runs"),
        "Cause|both": ("both_right", "both_runs"),
        "Question|data": ("right_data_question", "runs"),
        "Question|game": ("right_game_question", "runs"),
        "Other|part": ("right_faulty_part", "runs"),
        "Other|fix": ("fix_works", "runs"),
        "Other|no answer": ("no_answer", "runs"),
    }
    rows = []
    for (llm, llm_name), (agent, name) in _pairs(settings.llms, settings.agents):
        own = _select(answers, llm=llm, agent=agent, label=LabelKind.HIDDEN)
        rows.append(
            {"LLM": llm_name, "Agent": name}
            | {
                f"{title} /{_only(own[of])}": _only(own[right])
                for title, (right, of) in columns.items()
            }
        )
    return pd.DataFrame(rows)


def effects(comparisons: Tables, settings: PaperSettings) -> pd.DataFrame:
    """Percentage points, with the 95% interval."""
    rows = []
    for one in settings.effects:
        found = _select(
            comparisons[one.test], comparison=one.comparison, outcome=MAIN_OUTCOME
        ).set_index("llm")
        test = SECOND if one.test == SECOND else MAIN
        rows.append(
            {"Comparison": one.row, "Test": test}
            | {
                name: _with_interval(found.loc[llm], "change")
                for llm, name in settings.llms.items()
            }
        )
    return pd.DataFrame(rows)


def wrong_answers(wrong: pd.DataFrame, settings: PaperSettings) -> pd.DataFrame:
    """Why was the cause wrong? Only our own agents: the ready-made one does not use our checks.

    `not seen`: it never saw the clue. `only seen`: it saw the clue, but did not name it.
    `named`: the clue is in its evidence, and the cause is still wrong.
    """
    columns = {
        "wrong": "wrong",
        "no_answer": "no answer",
        "did_not_look": "not seen",
        "saw_but_did_not_name": "only seen",
        "named_but_wrong": "named",
    }
    hidden = wrong[wrong["label"] == LabelKind.HIDDEN]
    rows = []
    for (llm, llm_name), (agent, name) in _pairs(settings.llms, settings.agents):
        own = hidden[(hidden["llm"] == llm) & (hidden["agent"] == agent)]
        if len(own):
            counts = {title: int(own[column].sum()) for column, title in columns.items()}
            rows.append({"LLM": llm_name, "Agent": name, **counts})
    return pd.DataFrame(rows)


def case_groups(effects: pd.DataFrame, settings: PaperSettings) -> pd.DataFrame:
    """The harm of a wrong season for the old agent, in each group of cases."""
    shown = {name: title for name, title in settings.labels.items() if name != LabelKind.HIDDEN}
    old = _select(effects, agent=AgentKind.NORMAL, outcome=MAIN_OUTCOME)
    old = old[old["label"].isin(shown)]
    rows = []
    for group in old["cases"].unique():
        own = old[old["cases"] == group]
        row: dict[str, object] = {"Cases": group, "n": _only(own["runs"])}
        for (llm, llm_name), (label, title) in _pairs(settings.llms, shown):
            one = _select(own, llm=llm, label=label)
            row[f"{llm_name}|{title}"] = _with_interval(one.iloc[0], "effect")
        rows.append(row)
    return pd.DataFrame(rows)


def shares_for_figure(answers: pd.DataFrame, settings: PaperSettings) -> pd.DataFrame:
    """The share of right causes for every LLM, agent and label, with the names of the paper."""
    shown = answers[
        answers["llm"].isin(settings.llms)
        & answers["agent"].isin(settings.agents)
        & answers["label"].isin(settings.labels)
    ]
    return shown.assign(
        llm=shown["llm"].map(settings.llms), agent=shown["agent"].map(settings.agents)
    )[["llm", "agent", "label", "right_cause_percent"]]


def effects_for_figure(effects: pd.DataFrame, settings: PaperSettings) -> pd.DataFrame:
    """The label effect in all cases, only for the agents of the paper."""
    shown = effects[
        (effects["cases"] == ALL_CASES)
        & (effects["outcome"] == MAIN_OUTCOME)
        & effects["agent"].isin(settings.agents)
    ]
    return shown.assign(llm=shown["llm"].map(settings.llms))


def _pairs(
    first: Mapping[str, str], second: Mapping[str, str]
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    return [(one, other) for one in first.items() for other in second.items()]


def _select(table: pd.DataFrame, **wanted: str) -> pd.DataFrame:
    """The rows with these values. No row is an error, so that no table has a silent gap."""
    for column, value in wanted.items():
        table = table[table[column] == value]
    if table.empty:
        raise ValueError(f"no results for {wanted}")
    return table


def _only(values: pd.Series) -> int:
    different: Sequence[int] = values.unique().tolist()
    if len(different) != 1:
        raise ValueError(f"one value is needed, but there are {different}")
    return int(different[0])


def _with_interval(row: pd.Series, name: str) -> str:
    return f"{row[name]:.1f} [{row['low']:.1f}, {row['high']:.1f}]"

"""Compare saved agent runs with the truth, and with each other. Agents never use this file."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any

import pandas as pd

from whyfail.application.ports import Tracker
from whyfail.domain.cases import Truth
from whyfail.domain.causes import Cause, FaultyPart
from whyfail.domain.diagnosis import Diagnosis
from whyfail.domain.measures import Measure
from whyfail.domain.scoring import score_answer

Record = Mapping[str, Any]

_ONE_RUN = ["case", "llm", "agent", "label", "season_shown"]
_ONE_SET = ["llm", "agent", "label", "setup"]
_PARTS = ["cause", "faulty_part", "action"]
QUESTIONS = ["cause", "data_question", "game_question", "faulty_part", "action"]


def newest_runs(records: Iterable[Record]) -> list[Record]:
    """Only the newest texts and settings of every agent count."""
    records = list(records)
    newest = {(record["llm"], record["agent"]): record["setup"] for record in records}
    return [one for one in records if one["setup"] == newest[one["llm"], one["agent"]]]


def first_runs(records: Iterable[Record]) -> list[Record]:
    """The first finished run of every case, so a repeated run never changes a result.

    A failed run counts until it was done again.
    """
    chosen: dict[tuple[Any, ...], Record] = {}
    for record in newest_runs(records):
        key = tuple(record[name] for name in _ONE_RUN)
        if key not in chosen or chosen[key]["error"]:
            chosen[key] = record
    return list(chosen.values())


def score_runs(records: Iterable[Record], truth: pd.DataFrame) -> pd.DataFrame:
    """One row for each finished run. Failed runs are not here."""
    truths = {row["case"]: read_truth(row) for row in truth.to_dict("records")}
    finished = [record for record in records if not record["error"]]
    table = pd.DataFrame([_score(record, truths[record["case"]]) for record in finished])
    order = {"kind": "stable", "ignore_index": True}
    return table.fillna({"season_shown": ""}).sort_values(_ONE_RUN, **order)


def compare_repeats(records: Iterable[Record]) -> pd.DataFrame:
    """How stable are the answers? Compare every repeated run with the first run of its case.

    Both runs have the same label, texts and settings. An empty table means: no repeated runs.
    """
    first: dict[tuple[Any, ...], Record] = {}
    rows = []
    for record in records:
        key = tuple(record[name] for name in (*_ONE_RUN, "setup"))
        if key in first and not record["error"]:
            one_set = {name: record[name] for name in _ONE_SET}
            rows.append({**one_set, **_what_is_the_same(first[key], record)})
        elif not record["error"]:
            first[key] = record
    if not rows:
        return pd.DataFrame()
    same = pd.DataFrame(rows).groupby(_ONE_SET)
    return same.sum().assign(repeats=same.size()).reset_index()


def read_truth(row: Mapping[str, Any]) -> Truth:
    """One line of `truth.csv`."""
    clues = tuple(Measure(clue) for clue in row["clues"].split("; "))
    return Truth(
        row["case"], Cause(row["cause"]), FaultyPart(row["faulty_part"]), row["season"], clues
    )


def count_right(scores: pd.DataFrame) -> pd.DataFrame:
    """How many answers were right, for each LLM, agent, label and setup."""
    columns = [*(f"right_{question}" for question in QUESTIONS), "clue_in_evidence"]
    right = scores.groupby(_ONE_SET)[columns]
    return right.sum().assign(runs=right.size()).reset_index()


def right_by_truth(scores: pd.DataFrame) -> pd.DataFrame:
    """Right causes for every true cause, for example "13 of 15".

    Most cases have broken data, so one total would hide the other causes.
    """
    causes = scores.groupby([*_ONE_SET, "truth"])["right_cause"]
    shown = causes.sum().astype(str) + " of " + causes.size().astype(str)
    return shown.unstack(fill_value="-").rename_axis(columns=None).reset_index()


def track_scores(scores: pd.DataFrame, tracker: Tracker) -> None:
    """Save the counts, to compare the versions of a prompt later."""
    for row in count_right(scores).to_dict("records"):
        settings = {name: row.pop(name) for name in _ONE_SET}
        tracker.log_run(
            experiment="agent-scores",
            name=f"{settings['agent']} {settings['llm']} {settings['label']}",
            settings=settings,
            numbers={name: float(value) for name, value in row.items()},
        )


def describe_scores(scores: pd.DataFrame, repeats: pd.DataFrame) -> str:
    """One short line for every run, and the counts below."""
    shown = scores[["case", "llm", "agent"]].assign(
        season=scores["season_shown"].replace("", "hidden"),
        truth=scores["truth"],
        answer=scores["answer"],
        **{
            title: scores[column].map({True: "right", False: "-"})
            for title, column in (("part", "right_faulty_part"), ("action", "right_action"))
        },
        clue_cited=scores["clue_in_evidence"].map({True: "yes", False: "-"}),
        season_guess=scores["season_guess"],
    )
    parts = [shown.to_string(index=False)]
    parts += ["Right answers\n" + count_right(scores).to_string(index=False)]
    by_truth = right_by_truth(scores).to_string(index=False)
    parts += ["Right causes, for every true cause\n" + by_truth]
    if len(repeats):
        parts += ["Repeated runs: how often was it the same?\n" + repeats.to_string(index=False)]
    return "\n\n".join(parts)


def _what_is_the_same(old: Record, new: Record) -> dict[str, bool]:
    answers = [record["answer"] or {} for record in (old, new)]
    checks = [
        [(call["function"], call["arguments"]) for call in record["calls"] if call["number"]]
        for record in (old, new)
    ]
    return {
        **{f"same_{part}": answers[0].get(part) == answers[1].get(part) for part in _PARTS},
        "same_checks": checks[0] == checks[1],
    }


def _score(record: Record, truth: Truth) -> dict[str, Any]:
    """`looked_at_clues`: did the agent run every check that shows a clue of the true cause?

    `clue_in_evidence`: does it name at least one of them? If not, a right answer was luck.
    """
    answer = Diagnosis.from_arguments(record["answer"]) if record["answer"] else None
    evidence = answer.evidence if answer else ()
    measures = {
        call["number"]: call["arguments"].get("measure")
        for call in record["calls"]
        if call["number"] is not None
    }
    return {
        **{name: record[name] for name in (*_ONE_RUN, "setup")},
        "truth": truth.cause.value,
        "answer": answer.cause.value if answer else "no answer",
        **{f"right_{name}": value for name, value in asdict(score_answer(answer, truth)).items()},
        "checks": len(measures),
        "looked_at_clues": set(truth.clues) <= set(measures.values()),
        "clue_in_evidence": any(measures[number] in truth.clues for number in evidence),
        "season_guess": record["season_guess"],
        "right_season": record["season_guess"] == truth.season,
    }

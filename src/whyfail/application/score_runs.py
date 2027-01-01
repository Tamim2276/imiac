"""Compare saved agent runs with the truth, and with each other. Agents never use this file."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict
from typing import Any

import pandas as pd

from whyfail.application.agent_checks import measures_in
from whyfail.application.agent_questions import AgentKind
from whyfail.application.check_fix import FIXES
from whyfail.application.ports import Tracker
from whyfail.application.simple_answers import NO_LLM
from whyfail.domain.cases import Truth
from whyfail.domain.causes import Action, Cause, FaultyPart, Verdict
from whyfail.domain.measures import Measure
from whyfail.domain.scoring import score_answer

Record = Mapping[str, Any]

_ONE_RUN = ["case", "llm", "agent", "label", "season_shown"]
_ONE_SET = ["llm", "agent", "label", "setup"]
_PARTS = ["cause", "faulty_part", "action"]
QUESTIONS = ["cause", "data_question", "game_question", "faulty_part", "action"]

# The normal agent does not have the measure that shows repeated wickets directly. For it, more
# wickets than batters is the same clue.
_WICKETS_AND_BATTERS = {Measure.WICKETS, Measure.BATTERS}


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
    """One row for each finished run. Failed runs are not here.

    `also_right_part`: for some new faults (stage 2), a second name of the faulty part is right too.
    """
    rows = {row["case"]: row for row in truth.to_dict("records")}
    truths = {case: (read_truth(row), working_fixes(row)) for case, row in rows.items()}
    finished = [record for record in records if not record["error"]]
    table = pd.DataFrame([_score(record, *truths[record["case"]]) for record in finished])
    if "also_right_part" in truth:
        also_right = truth.set_index("case")["also_right_part"]
        second = [
            bool(one["answer"]) and one["answer"]["faulty_part"] == also_right[one["case"]]
            for one in finished
        ]
        table["right_faulty_part"] |= pd.Series(second, index=table.index, dtype=bool)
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
    """One line of `truth.csv`. The new faults (stage 2) have no clues: no measure is for them."""
    clues = row["clues"] if isinstance(row["clues"], str) else ""
    clues = tuple(Measure(clue) for clue in clues.split("; ") if clue)
    return Truth(
        row["case"], Cause(row["cause"]), FaultyPart(row["faulty_part"]), row["season"], clues
    )


def working_fixes(row: Mapping[str, Any]) -> set[Action]:
    """Which actions really solve this case? On Day 5, we tried every fix on the real data.

    If the data is right, a repair loads the same data again. So then it is like doing nothing.
    """
    works = {fix for fix in FIXES if str(row.get(f"{fix}_works")) == "True"}
    if FaultyPart(row["faulty_part"]) is FaultyPart.NONE and Action.REPAIR in works:
        works.add(Action.DO_NOTHING)
    return works


def count_right(scores: pd.DataFrame) -> pd.DataFrame:
    """How many answers were right, for each LLM, agent, label and setup."""
    columns = [*(f"right_{question}" for question in QUESTIONS), "fix_works", "clue_in_evidence"]
    right = scores.groupby(_ONE_SET)[columns]
    return right.sum().assign(runs=right.size()).reset_index()


def right_by_truth(scores: pd.DataFrame) -> pd.DataFrame:
    """Right causes for every true cause, for example "13 of 15".

    Most cases have broken data, so one total would hide the other causes.
    """
    return _count(scores, "right_cause", scores["truth"])


def small_questions(scores: pd.DataFrame) -> pd.DataFrame:
    """Do the small questions alone find the broken data? Only the split agent asks them.

    A run gives an alarm if at least one small question found a broken rule of cricket.
    """
    split = scores[scores["agent"] == AgentKind.SPLIT]
    broken = split["truth"] != Cause.GAME_CHANGED
    kinds = broken.map({True: "broken data found", False: "false alarms"}).rename("alarm")
    return _count(split, "small_alarm", kinds)


def _count(scores: pd.DataFrame, column: str, by: pd.Series) -> pd.DataFrame:
    """How often is this true? One row for each LLM, agent, label and setup."""
    groups = scores.groupby([*(scores[name] for name in _ONE_SET), by])[column]
    shown = groups.sum().astype(str) + " of " + groups.size().astype(str)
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
    """One short line for every agent run, and the counts below. There, all methods are compared."""
    runs = scores[scores["llm"] != NO_LLM]
    shown = runs[["case", "llm", "agent"]].assign(
        season=runs["season_shown"].replace("", "hidden"),
        truth=runs["truth"],
        answer=runs["answer"],
        **{
            title: runs[column].map({True: "right", False: "-"})
            for title, column in (("part", "right_faulty_part"), ("action", "right_action"))
        },
        clue_cited=runs["clue_in_evidence"].map({True: "yes", False: "-"}),
        season_guess=runs["season_guess"],
    )
    parts = [shown.to_string(index=False)]
    parts += ["Right answers\n" + count_right(scores).to_string(index=False)]
    by_truth = right_by_truth(scores).to_string(index=False)
    parts += ["Right causes, for every true cause\n" + by_truth]
    if len(small := small_questions(scores)):
        parts += ["The small questions alone\n" + small.to_string(index=False)]
    if len(repeats):
        parts += ["Repeated runs: how often was it the same?\n" + repeats.to_string(index=False)]
    return "\n\n".join(parts)


def _measures_shown(check: Record) -> set[str]:
    """In stage 2, a measure can also be a rule that an LLM wrote."""
    measure = check["arguments"].get("measure")
    if measure and measure not in set(Measure):
        return {measure}
    return measures_in(check["function"], check["arguments"])


def _named_measures(answer: Mapping[str, Any] | None, checks: Iterable[Record]) -> set[str]:
    """The evidence has names of measures. The first agent (Day 6) gave numbers of its checks."""
    measures = {check["number"]: check["arguments"].get("measure") for check in checks}
    return {measures.get(one, one) for one in answer["evidence"]} if answer else set()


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


def _score(record: Record, truth: Truth, fixes: Collection[Action]) -> dict[str, Any]:
    """`fix_works`: is the model right again after the action that the agent chose?

    `looked_at_clues`: did the agent see every measure that shows the true cause?

    `clue_in_evidence`: does it name at least one of them? If not, a right answer was luck.
    """
    answer = record["answer"]
    checks = [call for call in record["calls"] if call["number"] is not None]
    seen = {one for check in checks for one in _measures_shown(check)}
    named = _named_measures(answer, checks)
    if seen >= _WICKETS_AND_BATTERS:
        seen.add(Measure.STAYS_AFTER_WICKET)
    if named & _WICKETS_AND_BATTERS:
        named.add(Measure.STAYS_AFTER_WICKET)
    return {
        **{name: record[name] for name in (*_ONE_RUN, "setup")},
        "truth": truth.cause.value,
        "answer": answer["cause"] if answer else "no answer",
        **{f"right_{name}": value for name, value in asdict(score_answer(answer, truth)).items()},
        "fix_works": bool(answer) and answer["action"] in fixes,
        "small_alarm": any(
            clue["verdict"] == Verdict.BROKEN_RULE for clue in record.get("clues", {}).values()
        ),
        "checks": len(checks),
        "looked_at_clues": set(truth.clues) <= seen,
        "clue_in_evidence": bool(set(truth.clues) & named),
        "season_guess": record["season_guess"],
        "right_season": record["season_guess"] == truth.season,
    }

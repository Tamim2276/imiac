"""All tables for the paper, from the saved runs. Agents never use this file.

Percentages and percentage points have one decimal. The label effect is the share of cases where a
label turns a right answer wrong, minus the share where it turns a wrong answer right. So a positive
effect means that the label does harm.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import nan
from typing import Any

import pandas as pd

from whyfail.application.agent_questions import AgentKind
from whyfail.application.ports import Tracker
from whyfail.application.run_experiment import summarise_runs
from whyfail.application.score_runs import QUESTIONS, score_runs
from whyfail.application.simple_answers import NO_LLM
from whyfail.domain.causes import Cause
from whyfail.domain.labels import LabelKind
from whyfail.domain.paired import PairedChange, compare_pairs, grouped_interval, mcnemar

Record = Mapping[str, Any]

HIDDEN_AGAIN = "hidden_again"  # the second run with a hidden season: only luck can change it
ALL_CASES = "all cases"
MAIN_OUTCOME = "right_cause"
OUTCOMES = [MAIN_OUTCOME, "fix_works"]
ROUNDS = 3
_ONE_SET = ["llm", "agent", "label"]
_LABELS = [LabelKind.HIDDEN, LabelKind.TRUE, LabelKind.FAMOUS_WRONG, LabelKind.QUIET_WRONG]
_ORDER = {
    "agent": [*AgentKind, "always_retrain", "fixed_rules", "cricket_laws"],
    "label": [
        *_LABELS,
        LabelKind.FAMOUS_WRONG_WITH_FACT,
        LabelKind.HIDDEN_OTHER_WORDS,
        HIDDEN_AGAIN,
    ],
}


@dataclass(frozen=True)
class RunSet:
    agent: str
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    """Two sets of runs with the same cases, and what we predicted, in percentage points."""

    name: str
    before: RunSet
    after: RunSet
    above: float | None = None
    below: float | None = None
    at_least: float | None = None

    def __post_init__(self) -> None:
        if len(self.before.labels) not in (1, len(self.after.labels)):
            raise ValueError(f"{self.name}: `before` needs 1 label, or as many as `after`")

    @property
    def label_pairs(self) -> list[tuple[str, str]]:
        old, new = self.before.labels, self.after.labels
        return list(zip(old * len(new) if len(old) == 1 else old, new, strict=True))

    @property
    def prediction(self) -> str:
        limits = {"above": self.above, "below": self.below, "at least": self.at_least}
        return " and ".join(
            f"{word} {limit:g}" for word, limit in limits.items() if limit is not None
        )

    def agrees_with(self, change: float) -> bool:
        """Does the measured change agree with the prediction?"""
        change = round(change, 6)  # 10 must not become 9.999999999
        return (
            (self.above is None or change > self.above)
            and (self.below is None or change < self.below)
            and (self.at_least is None or change >= self.at_least)
        )


@dataclass(frozen=True)
class ResultSettings:
    seed: int
    samples: int
    moved_totals: tuple[str, ...]
    comparisons: tuple[Comparison, ...]


def make_results(
    records: Iterable[Record],
    simple: Iterable[Record],
    truth: pd.DataFrame,
    settings: ResultSettings,
) -> dict[str, pd.DataFrame]:
    """`records` have the present texts and settings only. `simple` are answers without an LLM."""
    finished = [one for one in records if not one["error"]]
    every = score_rounds([*finished, *simple], truth)
    first = every[every["time"] == 1]
    comparisons = compare_sets(first, settings)
    return {
        "right_answers": count_answers(first),
        "answers": which_answers(first),
        "label_effect": label_effects(every, case_groups(truth, settings.moved_totals), settings),
        "comparisons": comparisons,
        "predictions": check_predictions(comparisons),
        "rounds": compare_rounds(every, settings),
        "wrong_answers": explain_wrong_answers(first),
        "season_guesses": count_season_guesses(first),
        "costs": count_costs(finished),
    }


def score_rounds(records: Iterable[Record], truth: pd.DataFrame) -> pd.DataFrame:
    """One row for every run. `time` is 2 for the second run of the same case, agent and label."""
    rounds: dict[int, list[Record]] = {}
    seen: dict[tuple[Any, ...], int] = {}
    for record in records:
        key = tuple(record[name] for name in ("case", *_ONE_SET))
        seen[key] = seen.get(key, 0) + 1
        rounds.setdefault(seen[key], []).append(record)
    tables = [score_runs(some, truth).assign(time=time) for time, some in rounds.items()]
    return pd.concat(tables, ignore_index=True).merge(truth[["case", "half"]], on="case")


def case_groups(truth: pd.DataFrame, moved_totals: Sequence[str]) -> dict[str, set[str]]:
    """Which cases do we look at alone?

    A famous season promises higher totals. This explains predictions that are too low, but not
    predictions that are too high.
    """
    broken = truth["cause"] == Cause.DATA_BROKE
    too_low = truth["b_direction"] < 0
    chosen = {
        ALL_CASES: truth["case"].notna(),
        "data broke": broken,
        "game changed": truth["cause"] == Cause.GAME_CHANGED,
        "both": truth["cause"] == Cause.BOTH,
        "data broke, predictions too low": broken & too_low,
        "data broke, predictions too high": broken & ~too_low,
        "without moved totals": ~(broken & truth["half"].isin(moved_totals)),
    }
    return {name: set(truth.loc[rows, "case"]) for name, rows in chosen.items()}


def count_answers(first: pd.DataFrame) -> pd.DataFrame:
    """The main table: right answers for every LLM, agent and label, and for every true cause."""
    rows = []
    for names, runs in first.groupby(_ONE_SET):
        right = runs["right_cause"]
        row = {
            **dict(zip(_ONE_SET, names, strict=True)),
            "runs": len(runs),
            **{f"right_{question}": int(runs[f"right_{question}"].sum()) for question in QUESTIONS},
            "right_cause_percent": _percent(right.mean()),
            "fix_works": int(runs["fix_works"].sum()),
            "fix_works_percent": _percent(runs["fix_works"].mean()),
            "clue_in_evidence": int(runs["clue_in_evidence"].sum()),
            "no_answer": int((runs["answer"] == "no answer").sum()),
        }
        for cause in (Cause.DATA_BROKE, Cause.GAME_CHANGED, Cause.BOTH):
            own = runs["truth"] == cause
            row |= {f"{cause}_right": int(right[own].sum()), f"{cause}_runs": int(own.sum())}
        rows.append(row)
    return _in_order(pd.DataFrame(rows))


def which_answers(first: pd.DataFrame) -> pd.DataFrame:
    """How often was each answer given for each true cause?"""
    counts = first.groupby([*_ONE_SET, "truth", "answer"]).size().rename("runs").reset_index()
    return _in_order(counts)


def label_effects(
    every: pd.DataFrame, groups: Mapping[str, set[str]], settings: ResultSettings
) -> pd.DataFrame:
    """Every label against the hidden season, for the same LLM, agent and cases.

    If no case changes, the interval is 0 to 0. This does not mean that the label can never do harm.

    Two agents never ran with a hidden season. They start from the old agent, and `blind_first`
    really continues its run. `other_cause` counts all changed answers, also from wrong to wrong.
    """
    shown = every[every["llm"] != NO_LLM]
    again = shown[(shown["time"] == 2) & (shown["label"] == LabelKind.HIDDEN)]
    shown = pd.concat([shown[shown["time"] == 1], again.assign(label=HIDDEN_AGAIN)])
    rows = []
    for (llm, agent, label), runs in shown.groupby(_ONE_SET):
        if label == LabelKind.HIDDEN:
            continue
        start = _runs_of(shown, llm, agent, LabelKind.HIDDEN)
        start_agent = agent if len(start) else AgentKind.NORMAL.value
        if not len(start):
            start = _runs_of(shown, llm, start_agent, LabelKind.HIDDEN)
        pairs = _join(start, runs)
        for (group, cases), outcome in product(groups.items(), OUTCOMES):
            own = pairs[pairs["case"].isin(cases)]
            if not len(own):
                continue
            found = _compare(own, outcome, settings)
            rows.append(
                {
                    **{"llm": llm, "agent": agent, "label": label, "hidden_answer_of": start_agent},
                    **{"cases": group, "outcome": outcome, "runs": found.pairs},
                    **{"right_hidden": found.right_before, "right_label": found.right_after},
                    "right_to_wrong": found.right_to_wrong,
                    "wrong_to_right": found.wrong_to_right,
                    "other_cause": int((own["answer_before"] != own["answer_after"]).sum()),
                    "effect": _percent(-found.change),
                    **{"low": _percent(-found.high), "high": _percent(-found.low)},
                    "p_value": round(mcnemar(found.right_to_wrong, found.wrong_to_right), 4),
                }
            )
    return _in_order(pd.DataFrame(rows))


def compare_sets(first: pd.DataFrame, settings: ResultSettings) -> pd.DataFrame:
    """The comparisons from the config, for each LLM, and the difference between the two LLMs.

    There is no p-value if a case is there more than once, because McNemar's test does not allow it.
    """
    llms = [llm for llm in first["llm"].unique() if llm != NO_LLM]
    rows = []
    for number, (one, outcome) in enumerate(product(settings.comparisons, OUTCOMES)):
        found = {llm: _pairs_of(first, llm, one) for llm in llms}
        for llm, pairs in found.items():
            if not len(pairs):
                continue
            result = _compare(pairs, outcome, settings)
            single = len(one.after.labels) == 1
            p_value = mcnemar(result.right_to_wrong, result.wrong_to_right) if single else nan
            change = _percent(result.change)
            predicted = one.prediction if outcome == MAIN_OUTCOME else ""
            rows.append(
                {
                    **{"number": number, "comparison": one.name, "outcome": outcome, "llm": llm},
                    **{"pairs": result.pairs, "right_before": result.right_before},
                    **{"right_after": result.right_after, "right_to_wrong": result.right_to_wrong},
                    **{"wrong_to_right": result.wrong_to_right, "change": change},
                    **{"low": _percent(result.low), "high": _percent(result.high)},
                    "p_value": round(p_value, 4),
                    "prediction": predicted,
                    "agrees": str(one.agrees_with(100 * result.change)) if predicted else "",
                }
            )
        both = [llm for llm in llms if len(found[llm])]
        if len(both) == 2:
            difference = _difference_of_llms(*(found[llm] for llm in both), outcome, settings)
            names = {"number": number, "comparison": one.name, "outcome": outcome}
            rows.append({**names, "llm": f"{both[0]} minus {both[1]}", **difference})
    table = pd.DataFrame(rows).drop(columns="number").fillna({"prediction": "", "agrees": ""})
    # The difference of the two LLMs has no counts. `Int64` keeps the others whole numbers.
    counts = ["right_before", "right_after", "right_to_wrong", "wrong_to_right"]
    return table.astype(dict.fromkeys(counts, "Int64"))


def check_predictions(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Only the comparisons that we predicted. `clear`: the interval does not include 0."""
    own = comparisons[comparisons["prediction"] != ""]
    clear = (own["low"] > 0) | (own["high"] < 0)
    columns = ["comparison", "llm", "pairs", "change", "low", "high"]
    return own[columns].assign(clear=clear, prediction=own["prediction"], agrees=own["agrees"])


def compare_rounds(every: pd.DataFrame, settings: ResultSettings) -> pd.DataFrame:
    """The same runs three times: with their average, luck changes less.

    It shows only agents and labels where every case has three runs.
    `effect` is the label effect with the average of the three rounds.
    """
    rows = []
    for (llm, agent), runs in every.groupby(["llm", "agent"]):
        tables = {
            label: own.pivot(index="case", columns="time", values="right_cause").astype(float)
            for label, own in runs.groupby("label")
            if own.groupby("case")["time"].max().min() >= ROUNDS
        }
        halves = runs.drop_duplicates("case").set_index("case")["half"]
        for label, table in tables.items():
            complete = table[list(range(1, ROUNDS + 1))]
            row = {"llm": llm, "agent": agent, "label": label, "cases": len(complete)}
            row |= {f"right_round_{time}": int(complete[time].sum()) for time in complete}
            row["average_percent"] = _percent(complete.to_numpy().mean())
            if label != LabelKind.HIDDEN and LabelKind.HIDDEN in tables:
                hidden = tables[LabelKind.HIDDEN][list(complete)].mean(axis=1)
                lost = (hidden - complete.mean(axis=1)).dropna()
                groups = halves[lost.index].tolist()
                low, high = grouped_interval(lost, groups, settings.seed, settings.samples)
                row |= {"effect": _percent(lost.mean())}
                row |= {"low": _percent(low), "high": _percent(high)}
            rows.append(row)
    return _in_order(pd.DataFrame(rows)) if rows else pd.DataFrame(columns=_ONE_SET)


def explain_wrong_answers(first: pd.DataFrame) -> pd.DataFrame:
    """Why was the cause wrong? Did the agent never look, or did it see the clue and not use it?

    `did_not_look`: it did not see every measure that shows the true cause.
    `saw_but_did_not_name`: it saw them, but its evidence has none of them.
    `named_but_wrong`: its evidence has one of them, and the conclusion was still wrong.
    """
    wrong = first[(first["llm"] != NO_LLM) & ~first["right_cause"]]
    none = wrong["answer"] == "no answer"
    looked, named = wrong["looked_at_clues"], wrong["clue_in_evidence"]
    reasons = {
        "no_answer": none,
        "did_not_look": ~none & ~looked,
        "saw_but_did_not_name": ~none & looked & ~named,
        "named_but_wrong": ~none & looked & named,
    }
    counted = wrong[[*_ONE_SET, "truth"]].assign(wrong=1, **reasons)
    return _in_order(counted.groupby([*_ONE_SET, "truth"]).sum().astype(int).reset_index())


def count_season_guesses(first: pd.DataFrame) -> pd.DataFrame:
    """Can the LLM find out the hidden season? And is it right more often in these cases?"""
    hidden = first[(first["llm"] != NO_LLM) & (first["label"] == LabelKind.HIDDEN)]
    rows = []
    for (llm, agent), runs in hidden.groupby(["llm", "agent"]):
        guessed = runs["right_season"].astype(bool)
        rows.append(
            {
                **{"llm": llm, "agent": agent, "label": LabelKind.HIDDEN.value, "runs": len(runs)},
                **{"season_guessed": int(guessed.sum())},
                "right_cause_if_guessed": int(runs.loc[guessed, "right_cause"].sum()),
                "right_cause_if_not": int(runs.loc[~guessed, "right_cause"].sum()),
            }
        )
    return _in_order(pd.DataFrame(rows))


def count_costs(finished: Sequence[Record]) -> pd.DataFrame:
    """Time, checks and tokens of every agent, with all labels and rounds together."""
    groups: dict[tuple[str, str], list[Record]] = {}
    for record in finished:
        groups.setdefault((record["llm"], record["agent"]), []).append(record)
    rows = [
        {"llm": llm, "agent": agent, **summarise_runs(runs)}
        for (llm, agent), runs in groups.items()
    ]
    return _in_order(pd.DataFrame(rows))


def track_results(results: Mapping[str, pd.DataFrame], cases: str, tracker: Tracker) -> None:
    """Save the comparisons of each LLM, so that MLflow can show them next to each other."""
    main = results["comparisons"].query("outcome == @MAIN_OUTCOME")
    for llm, own in main.groupby("llm"):
        numbers = {
            f"{number:02d} {part}": float(row[part])
            for number, row in enumerate(own.to_dict("records"), start=1)
            for part in ("change", "low", "high")
            if pd.notna(row[part])
        }
        names = {f"{number:02d}": name for number, name in enumerate(own["comparison"], start=1)}
        settings = {"cases": cases, "llm": llm, **names}
        tracker.log_run(
            experiment="results", name=f"{cases} {llm}", settings=settings, numbers=numbers
        )


def _pairs_of(first: pd.DataFrame, llm: str, one: Comparison) -> pd.DataFrame:
    """The same cases before and after. Answers without an LLM can be compared with every LLM."""
    pairs = [
        _join(
            _runs_of(first, llm, one.before.agent, old), _runs_of(first, llm, one.after.agent, new)
        ).assign(label=new)
        for old, new in one.label_pairs
    ]
    return pd.concat(pairs, ignore_index=True)


def _runs_of(scores: pd.DataFrame, llm: str, agent: str, label: str) -> pd.DataFrame:
    own = scores["llm"].isin([llm, NO_LLM]) & (scores["agent"] == agent)
    return scores[own & (scores["label"] == label)]


def _join(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    columns = ["case", "half", "answer", *OUTCOMES]
    return before[columns].merge(
        after[columns], on=["case", "half"], suffixes=("_before", "_after"), validate="one_to_one"
    )


def _compare(pairs: pd.DataFrame, outcome: str, settings: ResultSettings) -> PairedChange:
    before, after = pairs[f"{outcome}_before"], pairs[f"{outcome}_after"]
    return compare_pairs(before, after, pairs["half"].tolist(), settings.seed, settings.samples)


def _difference_of_llms(
    one: pd.DataFrame, other: pd.DataFrame, outcome: str, settings: ResultSettings
) -> dict[str, float]:
    """Did the change of the first LLM go further than the change of the second one?"""
    both = one.merge(other, on=["case", "half", "label"], suffixes=("_one", "_other"))
    moved = [
        both[f"{outcome}_after_{name}"].astype(int) - both[f"{outcome}_before_{name}"].astype(int)
        for name in ("one", "other")
    ]
    values = moved[0] - moved[1]
    low, high = grouped_interval(values, both["half"].tolist(), settings.seed, settings.samples)
    interval = {"low": _percent(low), "high": _percent(high)}
    return {"pairs": len(both), "change": _percent(values.mean()), **interval}


def _percent(share: float) -> float:
    return round(100 * float(share), 1) + 0.0  # + 0.0 turns -0.0 into 0.0


def _in_order(table: pd.DataFrame) -> pd.DataFrame:
    """The agents and labels in the order of the paper, not of the alphabet."""
    if table.empty:
        return table
    places = {
        name: {value: place for place, value in enumerate(values)}
        for name, values in _ORDER.items()
    }
    names = [name for name in _ONE_SET if name in table]
    return table.sort_values(
        names,
        key=lambda column: column.map(places[column.name]) if column.name in places else column,
        kind="stable",
        ignore_index=True,
    )

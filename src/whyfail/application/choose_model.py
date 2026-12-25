"""Choose the settings of the score model, using old seasons only.

Each season is predicted by a model that learned from the seasons before it.
The seasons of the drift test must stay unseen here. Otherwise the test would not be fair.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from whyfail.application.ports import ScoreModel, Tracker
from whyfail.application.score_errors import find_errors, learn
from whyfail.domain.features import AVERAGES, FEATURES, STATE

INPUTS = {"match only": STATE, "all": FEATURES}


@dataclass(frozen=True)
class OldSeasons:
    """Learning starts in `first_season`. Every season in `test_seasons` is tested."""

    league: str
    first_season: int
    test_seasons: Sequence[int]


@dataclass(frozen=True)
class Try:
    """One model to compare. `inputs` is "match only" or "all"."""

    model: ScoreModel
    inputs: str = "all"
    settings: Mapping[str, float] = field(default_factory=dict)


def all_combinations(values: Mapping[str, Sequence[float]]) -> list[dict[str, float]]:
    """{"a": [1, 2], "b": [3]} gives {"a": 1, "b": 3} and {"a": 2, "b": 3}."""
    return [
        dict(zip(values, chosen, strict=True)) for chosen in itertools.product(*values.values())
    ]


def compare_tries(
    matches: pd.DataFrame, old: OldSeasons, tries: Iterable[Try], tracker: Tracker
) -> pd.DataFrame:
    """The average error of every try over all tested matches, best first."""
    rows = []
    for one in tries:
        settings = {"model": one.model.name, "inputs": one.inputs, **one.settings}
        error = _average_error(matches, old, one)
        tracker.log_run("model-settings", one.model.name, settings, {"average_error": error})
        rows.append({**settings, "average_error": error})
    return pd.DataFrame(rows).sort_values("average_error", kind="stable", ignore_index=True)


def input_importance(
    matches: pd.DataFrame,
    old: OldSeasons,
    model: ScoreModel,
    shuffles: int,
    seed: int,
    tracker: Tracker,
) -> pd.DataFrame:
    """How much larger is the average error if one input is mixed up between the matches?

    An input that does not matter here cannot raise an alert when it is broken.
    """
    rng = np.random.default_rng(seed)
    trained = [(tested, learn(before, model)) for before, tested in _splits(matches, old)]
    normal = pd.concat([find_errors(tested, predict) for tested, predict in trained]).abs().mean()
    groups = {
        **{name: [name] for name in FEATURES},
        "all from this match": STATE,
        "all averages": list(AVERAGES),
    }
    worse_by = {}
    for name, columns in groups.items():
        mixed = [
            find_errors(_mix(tested, columns, rng), predict)
            for _ in range(shuffles)
            for tested, predict in trained
        ]
        worse_by[name] = float(pd.concat(mixed).abs().mean() - normal)
    tracker.log_run("input-importance", model.name, {"shuffles": shuffles, "seed": seed}, worse_by)
    return pd.DataFrame(
        {"model": model.name, "input": list(worse_by), "worse_by": list(worse_by.values())}
    )


def _average_error(matches: pd.DataFrame, old: OldSeasons, one: Try) -> float:
    inputs = INPUTS[one.inputs]
    parts = [
        find_errors(tested, learn(before, one.model, inputs), inputs)
        for before, tested in _splits(matches, old)
    ]
    return float(pd.concat(parts).abs().mean())


def _splits(matches: pd.DataFrame, old: OldSeasons) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """For every tested season: all matches before it, and its own matches."""
    league = matches[(matches["league"] == old.league) & (matches["season"] >= old.first_season)]
    return [
        (league[league["season"] < season], league[league["season"] == season])
        for season in old.test_seasons
    ]


def _mix(matches: pd.DataFrame, columns: Sequence[str], rng: np.random.Generator) -> pd.DataFrame:
    """Give every match the values of another match. Columns of one group stay together."""
    mixed = matches.copy()
    mixed[list(columns)] = matches[list(columns)].to_numpy()[rng.permutation(len(matches))]
    return mixed

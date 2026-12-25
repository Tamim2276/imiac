"""Build lookalike pairs: a real change, and a bug in a normal season with the same direction.

Then let the fixed rules try them. If the rules find every cause, the bugs are too easy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import pandas as pd

from whyfail.application.baselines import broken_rules, cause_from_rules
from whyfail.application.leagues import League
from whyfail.application.match_bugs import BugSettings, copy_direction, measure_alert
from whyfail.application.ports import Tracker
from whyfail.domain.causes import Bug, Cause


@dataclass(frozen=True)
class Pair:
    """`changed` is a season with a real change. The bug goes into the season `normal`."""

    league: str
    changed: int
    normal: int
    bug: Bug


def try_pairs(
    leagues: Mapping[str, League],
    pairs: Sequence[Pair],
    settings: BugSettings,
    tolerance: float,
    seed: int,
) -> pd.DataFrame:
    """One row for each pair: both alerts, and what the fixed rules say about them."""
    return pd.DataFrame(
        [_try_pair(leagues[pair.league], pair, settings, tolerance, seed) for pair in pairs]
    )


def describe_pairs(table: pd.DataFrame) -> str:
    """Both sides of every pair next to each other, and the score of the rules."""
    lines = []
    for number, row in enumerate(table.to_dict("records"), start=1):
        bug = f"{row['league']} {row['normal']} with {row['bug']} ({row['size']:.0%})"
        lines += [
            f"{number}. {row['league']} {row['changed']}, real change  |  {bug}",
            f"   direction      {row['real_direction']:.1f}  |  {row['bug_direction']:.1f}",
            f"   average error  {row['real_error']:.1f}  |  {row['bug_error']:.1f}",
            f"   broken rules   {row['real_rules'] or 'none'}  |  {row['bug_rules'] or 'none'}",
            f"   rules say      {row['real_answer']}  |  {row['bug_answer']}"
            f"  ->  {'solved' if row['rules_right'] else 'NOT solved'}",
        ]
    solved = f"The fixed rules solve {table['rules_right'].sum()} of {len(table)} pairs"
    return "\n".join([*lines, solved])


def track_pairs(table: pd.DataFrame, settings: BugSettings, seed: int, tracker: Tracker) -> None:
    """Save every pair as one run."""
    for row in table.to_dict("records"):
        numbers = {name: value for name, value in row.items() if isinstance(value, float | bool)}
        tracker.log_run(
            experiment="lookalike-pairs",
            name=f"{row['league']} {row['changed']} {row['bug']}",
            settings={
                **{name: value for name, value in row.items() if name not in numbers},
                "seed": seed,
                "size_step": settings.size_step,
            },
            numbers={name: float(value) for name, value in numbers.items()},
        )


def _try_pair(
    league: League, pair: Pair, settings: BugSettings, tolerance: float, seed: int
) -> dict[str, object]:
    changed, normal = league.season(pair.changed), league.season(pair.normal)
    real = measure_alert(changed, league.predict)
    before = measure_alert(normal, league.predict)
    broken = copy_direction(normal, league.predict, pair.bug, real.direction, settings, seed)
    real_rules = broken_rules(changed, league.names, tolerance)
    bug_rules = broken_rules(broken.matches, league.names, tolerance)
    real_answer, bug_answer = cause_from_rules(real_rules), cause_from_rules(bug_rules)
    return {
        **asdict(pair),
        "size": broken.size,
        "real_direction": real.direction,
        "bug_direction": broken.alert.direction,
        "normal_direction": before.direction,
        "real_error": real.average_error,
        "bug_error": broken.alert.average_error,
        "normal_error": before.average_error,
        "real_rules": "; ".join(real_rules),
        "bug_rules": "; ".join(bug_rules),
        "real_answer": real_answer,
        "bug_answer": bug_answer,
        "rules_right": real_answer is Cause.GAME_CHANGED and bug_answer is Cause.DATA_BROKE,
    }

"""Build the test cases. A case has two groups of matches.

In part A, the old score model was right. Part B is where the alert comes from:
    game_changed  B is a half-season that really changed
    data_broke    B is a normal half-season with a bug that looks like a real change
    both          B really changed, and there is also a bug
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from whyfail.application.check_fix import FIXES, check_fix
from whyfail.application.half_seasons import HalfSeason, Kind, normal_before
from whyfail.application.match_bugs import (
    BrokenMatches,
    BugSettings,
    closest_try,
    innings_from_balls,
    measure_alert,
    try_sizes,
)
from whyfail.application.ports import Predictor, ScoreModel
from whyfail.domain.bugs import add_bug
from whyfail.domain.cases import Case, Truth
from whyfail.domain.causes import Bug, Cause, FaultyPart
from whyfail.domain.features import FEATURES
from whyfail.domain.hidden_names import hide_names
from whyfail.domain.innings import Matches
from whyfail.domain.measures import CLUE_OF_A_CHANGE, CLUES_OF_BUGS


class RejectedCaseError(Exception):
    """The case would not be fair, or its cause would not be sure."""


@dataclass(frozen=True)
class CasePlan:
    """`half` is part B. The bug copies the direction of `looks_like`, or of any real change.

    The last two are only for TOY DATA. A bug with a fixed `size` copies nothing. `late_runs` is a
    made-up change of the game: all runs after over 10 are multiplied by it.
    """

    half: str
    cause: Cause
    bug: Bug | None = None
    looks_like: str | None = None
    size: float | None = None
    late_runs: float | None = None


@dataclass(frozen=True)
class CaseRules:
    """`halves_before`: part A has at most so many half-seasons.

    `bug_share`: if only the data broke, at least this share of the alert comes from the bug.
    """

    halves_before: int
    bug_share: float


@dataclass(frozen=True, eq=False)
class BuiltCase:
    """`facts` are numbers for our own analysis. Like the truth, no agent may see them."""

    case: Case
    truth: Truth
    facts: Mapping[str, object]


@dataclass(frozen=True, eq=False)
class CaseBuilder:
    """`old_models` has the old score model of each league. `new_model` is for retraining."""

    halves: Mapping[str, HalfSeason]
    old_models: Mapping[str, Predictor]
    new_model: ScoreModel
    bugs: BugSettings
    rules: CaseRules

    def build(self, plan: CasePlan, case_id: str, seed: int) -> BuiltCase:
        half = self.halves[plan.half]
        old_model = self.old_models[half.league]
        part_a = _join(normal_before(self.halves, half)[-self.rules.halves_before :])
        clean = _change_game(half.matches, plan.late_runs) if plan.late_runs else half.matches
        part_b, bug_facts = clean, {"bug": "", "size": 0.0, "looks_like": ""}
        if plan.bug and plan.size:
            part_b = Matches(clean.innings, add_bug(clean.balls, plan.bug, plan.size, seed))
            bug_facts = {"bug": plan.bug, "size": plan.size, "looks_like": ""}
        elif plan.bug:
            broken, copied = self._copy_a_change(plan, half, old_model, seed)
            part_b = broken.matches
            bug_facts = {"bug": plan.bug, "size": broken.size, "looks_like": copied}

        facts = {"half": half.name, **bug_facts, "late_runs": plan.late_runs or 1.0}
        parts = {"a": part_a, "b": part_b, "b_clean": clean}
        for name, part in parts.items():
            alert = measure_alert(part, old_model)
            facts |= {
                f"{name}_matches": len(part.innings),
                f"{name}_error": alert.average_error,
                f"{name}_direction": alert.direction,
            }
        for action in FIXES:
            fix = check_fix(action, part_b, clean, old_model, self.new_model, seed)
            facts |= {
                f"{action}_error": fix.alert.average_error,
                f"{action}_direction": fix.alert.direction,
                f"{action}_works": fix.works,
            }
        return BuiltCase(
            _make_case(case_id, part_a, part_b, old_model, seed),
            _make_truth(case_id, plan, half),
            facts,
        )

    def _copy_a_change(
        self, plan: CasePlan, half: HalfSeason, old_model: Predictor, seed: int
    ) -> tuple[BrokenMatches, str]:
        """Add the bug in a size that copies a real change. Which one is tried first is random."""
        tries = try_sizes(half.matches, old_model, plan.bug, self.bugs, seed)
        reason = "the bug cannot copy any real change"
        for name in [plan.looks_like] if plan.looks_like else self._changes(seed):
            wanted = self.halves[name].alert.direction
            best = closest_try(tries, wanted)
            direction = best.alert.direction
            if abs(direction - wanted) > self.bugs.closest:
                continue
            from_bug = (direction - half.alert.direction) / direction
            if plan.cause is Cause.BOTH or from_bug >= self.rules.bug_share:
                return best, name
            reason = "too little of the alert would come from the bug"
        raise RejectedCaseError(reason)

    def _changes(self, seed: int) -> list[str]:
        names = [half.name for half in self.halves.values() if half.kind is Kind.CHANGED]
        return list(np.random.default_rng(seed).permutation(names))


def plan_main_cases(halves: Mapping[str, HalfSeason], both: Sequence[CasePlan]) -> list[CasePlan]:
    """Every real change, every bug in every normal half-season, and the given `both` cases.

    A half-season needs normal matches before it, for part A.
    """
    usable = [half for half in halves.values() if normal_before(halves, half)]
    changed = [half.name for half in usable if half.kind is Kind.CHANGED]
    normal = [half.name for half in usable if half.kind is Kind.NORMAL]
    return [
        *(CasePlan(name, Cause.GAME_CHANGED) for name in changed),
        *(CasePlan(name, Cause.DATA_BROKE, bug) for name in normal for bug in Bug),
        *both,
    ]


def build_cases(
    plans: Sequence[CasePlan], builder: CaseBuilder, prefix: str, seed: int, only_sure: bool
) -> tuple[list[BuiltCase], pd.DataFrame]:
    """Build the cases, and list the rejected ones with the reason.

    The order is random, so the number of a case says nothing about its cause. With `only_sure`,
    a case is also rejected if the right action does not really work.
    """
    built: list[BuiltCase] = []
    rejected = []
    for number in np.random.default_rng(seed).permutation(len(plans)):
        plan = plans[number]
        try:
            one = builder.build(plan, f"{prefix}_{len(built) + 1:03}", seed + int(number))
            if only_sure and not one.facts[f"{one.truth.right_action}_works"]:
                raise RejectedCaseError(f"{one.truth.right_action} does not work")
            built.append(one)
        except RejectedCaseError as reason:
            rejected.append((plan.half, plan.cause, plan.bug or "", str(reason)))
    columns = ["half", "cause", "bug", "reason"]
    return built, pd.DataFrame(rejected, columns=columns).sort_values(columns, ignore_index=True)


def truth_table(cases: Iterable[BuiltCase]) -> pd.DataFrame:
    """One row for each case: the truth, and the facts for our analysis."""
    return pd.DataFrame(
        {
            "case": one.truth.case_id,
            "cause": one.truth.cause,
            "faulty_part": one.truth.faulty_part,
            "right_action": one.truth.right_action,
            "season": one.truth.season,
            "clues": "; ".join(one.truth.clues),
            **one.facts,
        }
        for one in cases
    )


def _make_truth(case_id: str, plan: CasePlan, half: HalfSeason) -> Truth:
    changed = plan.cause is not Cause.DATA_BROKE
    return Truth(
        case_id,
        plan.cause,
        plan.bug.faulty_part if plan.bug else FaultyPart.NONE,
        f"{half.league} {half.season}",
        (*(CLUES_OF_BUGS[plan.bug] if plan.bug else ()), *(CLUE_OF_A_CHANGE if changed else ())),
    )


def _make_case(
    case_id: str, part_a: Matches, part_b: Matches, old_model: Predictor, seed: int
) -> Case:
    """The two tables that an agent may see, with the predictions of the old model."""
    parts = []
    for period, part in (("A", part_a), ("B", part_b)):
        innings = innings_from_balls(part)
        predicted = np.round(old_model(innings[FEATURES]), 1)
        parts.append(innings.assign(period=period, predicted=predicted))
    balls = pd.concat([part_a.balls, part_b.balls])
    return Case(case_id, *hide_names(pd.concat(parts), balls, seed))


def _change_game(matches: Matches, late_runs: float) -> Matches:
    """TOY DATA: the same first 10 overs, but then teams score more or fewer runs than before."""
    innings, later = matches.innings, matches.innings["total"] - matches.innings["runs_10"]
    total = (innings["runs_10"] + late_runs * later).round().astype(int)
    return Matches(innings.assign(total=total), matches.balls)


def _join(halves: Sequence[HalfSeason]) -> Matches:
    return Matches(
        pd.concat([half.matches.innings for half in halves]),
        pd.concat([half.matches.balls for half in halves]),
    )

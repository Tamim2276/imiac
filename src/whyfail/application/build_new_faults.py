"""Stage 2: test cases with the new faults, on normal half-seasons of all four leagues.

The rules are those of the main cases: part A was right, and the fault copies the direction of a
real change. New is that a fault can also be in the venues or teams. Then the score model looks up
the averages of the wrong names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from whyfail.application.build_cases import BuiltCase, CaseRules, RejectedCaseError
from whyfail.application.check_fix import FIXES, check_fix
from whyfail.application.half_seasons import HalfSeason, Kind, normal_before
from whyfail.application.leagues import League
from whyfail.application.match_bugs import (
    BrokenMatches,
    closest_try,
    innings_from_balls,
    measure_alert,
)
from whyfail.application.ports import ScoreModel
from whyfail.domain.cases import Case, Truth
from whyfail.domain.causes import Action, Cause
from whyfail.domain.features import AVERAGES, FEATURES, add_averages
from whyfail.domain.hidden_names import hide_names
from whyfail.domain.innings import Matches
from whyfail.domain.new_faults import (
    ErrorType,
    FaultValues,
    NewFault,
    Unit,
    add_new_fault,
    find_hits,
)

NAMES = list(AVERAGES.values())


@dataclass(frozen=True)
class NewFaultRules:
    """`largest_size` is a share of the balls, wickets or matches. `cases`: how many we want."""

    seed: int
    scale_by: int
    noise: tuple[float, float]
    size_step: float
    largest_size: Mapping[Unit, float]
    closest: float
    cases: int


@dataclass(frozen=True, eq=False)
class FoundFault:
    """A fault that copies a real change. `shift`: how far it can move the direction at most."""

    fault: NewFault
    half: HalfSeason
    broken: BrokenMatches
    looks_like: str
    shift: float
    seed: int


@dataclass(frozen=True, eq=False)
class NewFaultBuilder:
    """`halves` and `leagues` are those of both tests. `new_model` is for retraining."""

    halves: Mapping[str, HalfSeason]
    leagues: Mapping[str, League]
    new_model: ScoreModel
    case_rules: CaseRules
    rules: NewFaultRules
    prior_matches: int

    def try_sizes(self, half: HalfSeason, fault: NewFault, seed: int) -> list[BrokenMatches]:
        """The fault in every size. A size that hits no more rows than the last one is skipped."""
        largest = self.rules.largest_size[fault.unit]
        values = FaultValues(self.rules.scale_by, self.rules.noise)
        tries, last = [], -1
        for size in np.linspace(0, largest, round(largest / self.rules.size_step) + 1):
            hit = find_hits(half.matches, fault, size, seed)
            if hit.sum() == last:
                continue
            last = hit.sum()
            broken = add_new_fault(half.matches, fault, hit, values, seed)
            if fault.unit is Unit.MATCHES:
                broken = self._look_up_averages(broken, half.league)
            alert = measure_alert(broken, self.leagues[half.league].predict)
            tries.append(BrokenMatches(float(size), broken, alert))
        return tries

    def find(self, fault: NewFault, half: HalfSeason, seed: int) -> FoundFault:
        """The size that copies a real change. Which change is tried first is random."""
        tries = self.try_sizes(half, fault, seed)
        shift = max((one.alert.direction - half.alert.direction for one in tries), key=abs)
        reason = "too weak to copy a real change"
        for name in self._changes(seed):
            wanted = self.halves[name].alert.direction
            best = closest_try(tries, wanted)
            direction = best.alert.direction
            if abs(direction - wanted) > self.rules.closest:
                continue
            if (direction - half.alert.direction) / direction >= self.case_rules.bug_share:
                return FoundFault(fault, half, best, name, shift, seed)
            reason = "too little of the alert would come from the fault"
        raise RejectedCaseError(f"{reason} (moves the direction by {shift:.1f} at most)")

    def build(self, found: FoundFault, case_id: str) -> BuiltCase:
        half, fault, received = found.half, found.fault, found.broken.matches
        old_model = self.leagues[half.league].predict
        before = normal_before(self.halves, half)[-self.case_rules.halves_before :]
        part_a = Matches(
            pd.concat([one.matches.innings for one in before]),
            pd.concat([one.matches.balls for one in before]),
        )
        facts = {
            "half": half.name,
            "bug": fault.name,
            "error": fault.error,
            "size": found.broken.size,
            "looks_like": found.looks_like,
            "largest_shift": found.shift,
            "also_right_part": "; ".join(fault.faulty_part[1:]),
        }
        for name, part in {"a": part_a, "b": received, "b_clean": half.matches}.items():
            alert = measure_alert(part, old_model)
            facts |= {
                f"{name}_matches": len(part.innings),
                f"{name}_error": alert.average_error,
                f"{name}_direction": alert.direction,
            }
        names_are_right = received.innings[NAMES].equals(half.matches.innings[NAMES])
        for action in FIXES:
            fix = check_fix(action, received, half.matches, old_model, self.new_model, found.seed)
            facts |= {
                f"{action}_error": fix.alert.average_error,
                f"{action}_direction": fix.alert.direction,
                f"{action}_works": fix.works and (names_are_right or action is not Action.RETRAIN),
            }
        truth = Truth(
            case_id, Cause.DATA_BROKE, fault.faulty_part[0], f"{half.league} {half.season}", ()
        )
        return BuiltCase(self._make_case(case_id, part_a, found), truth, facts)

    def _make_case(self, case_id: str, part_a: Matches, found: FoundFault) -> Case:
        """The same two tables as in the main cases."""
        predict, part_b = self.leagues[found.half.league].predict, found.broken.matches
        parts = []
        for period, part in (("A", part_a), ("B", part_b)):
            innings = innings_from_balls(part)
            predicted = np.round(predict(innings[FEATURES]), 1)
            parts.append(innings.assign(period=period, predicted=predicted))
        balls = pd.concat([part_a.balls, part_b.balls])
        if not _shows_in_the_code(found.fault):
            return Case(case_id, *hide_names(pd.concat(parts), balls, found.seed))
        # A random code would repair a broken name. So we hide the right names, and then we add the
        # same fault to the codes: "Team_05" becomes "Téám_05" or "unknown".
        right = parts[1].assign(**{name: found.half.matches.innings[name] for name in NAMES})
        innings, balls = hide_names(pd.concat([parts[0], right]), balls, found.seed)
        in_b = innings["period"] == "B"
        hit = find_hits(found.half.matches, found.fault, found.broken.size, found.seed)
        values = FaultValues(self.rules.scale_by, self.rules.noise)
        damaged = add_new_fault(
            Matches(innings[in_b], balls), found.fault, hit, values, found.seed
        ).innings
        return Case(case_id, pd.concat([innings[~in_b], damaged]), balls)

    def _look_up_averages(self, part: Matches, league: str) -> Matches:
        """The averages of all earlier matches, but for the names as they are written now."""
        every = self.leagues[league].matches.innings
        rest = every[~every["match"].isin(part.innings["match"])]
        both = pd.concat([rest, part.innings], ignore_index=True)
        new = add_averages(both, self.prior_matches).tail(len(part.innings))
        columns = {name: new[name].to_numpy() for name in AVERAGES}
        return Matches(part.innings.assign(**columns), part.balls)

    def _changes(self, seed: int) -> list[str]:
        names = [half.name for half in self.halves.values() if half.kind is Kind.CHANGED]
        return list(np.random.default_rng(seed).permutation(names))


def build_new_fault_cases(
    builder: NewFaultBuilder, faults: Sequence[NewFault], prefix: str
) -> tuple[list[BuiltCase], pd.DataFrame]:
    """Take one case for each fault in turn, until there are enough. Also list the rejected ones.

    The half-seasons of a fault come in a random order. At the end, the cases get random numbers,
    so the number of a case says nothing about its fault.
    """
    rules = builder.rules
    rng = np.random.default_rng(rules.seed)
    normal = [
        half
        for half in builder.halves.values()
        if half.kind is Kind.NORMAL and normal_before(builder.halves, half)
    ]
    waiting = {
        number: list(rng.permutation(len(normal))) for number in rng.permutation(len(faults))
    }
    found: list[FoundFault] = []
    rejected = []
    while len(found) < rules.cases and any(waiting.values()):
        for number, halves in waiting.items():
            while halves and len(found) < rules.cases:
                place = halves.pop(0)
                fault, half = faults[number], normal[place]
                seed = rules.seed + int(number) * len(normal) + int(place)
                try:
                    one = builder.find(fault, half, seed)
                    if not builder.build(one, prefix).facts[f"{Action.REPAIR}_works"]:
                        raise RejectedCaseError("repair does not work")
                    found.append(one)
                    break
                except RejectedCaseError as reason:
                    rejected.append((fault.name, half.name, str(reason)))
    order = rng.permutation(len(found))
    built = [
        builder.build(found[place], f"{prefix}_{number:03}")
        for number, place in enumerate(order, start=1)
    ]
    columns = ["fault", "half", "reason"]
    return built, pd.DataFrame(rejected, columns=columns).sort_values(columns, ignore_index=True)


def _shows_in_the_code(fault: NewFault) -> bool:
    """A wrong name that exists gets its own code. All other wrong names need more care."""
    return fault.unit is Unit.MATCHES and fault.error is not ErrorType.OTHER_NAME


def count_new_faults(
    faults: Sequence[NewFault], truth: pd.DataFrame, rejected: pd.DataFrame
) -> pd.DataFrame:
    """One row for each fault: how many cases, and how many half-seasons did not work."""
    cases, others = truth["bug"].value_counts(), rejected["fault"].value_counts()
    return pd.DataFrame(
        {
            "fault": fault.name,
            "error": fault.error,
            "part": fault.part,
            "cases": int(cases.get(fault.name, 0)),
            "rejected": int(others.get(fault.name, 0)),
        }
        for fault in faults
    )

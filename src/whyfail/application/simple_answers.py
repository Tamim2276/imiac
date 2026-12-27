"""Answers without an LLM. An agent is only useful if it beats them.

    always_retrain   the game changed, whatever the data says
    fixed_rules      the usual data checks (`baselines.py`). A broken rule means broken data
    cricket_laws     a program that knows the three laws of cricket behind our four bugs

The last one shows how much the data can tell. It is no fair rival, because we wrote it for these
bugs. The agents get no hint: they must know the laws, and see which one is broken.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from whyfail.application.agent_run import AgentRun, as_record
from whyfail.application.baselines import broken_rules, cause_from_rules
from whyfail.domain.cases import RIGHT_ACTIONS, Case
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.diagnosis import DirectAnswer
from whyfail.domain.innings import Matches
from whyfail.domain.intervals import difference
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import Measure, measure_matches

NO_LLM = "no LLM"

_PART_OF_RULE = {
    "missing values": FaultyPart.BALLS,
    "repeated rows": FaultyPart.BALLS,
    "impossible values": FaultyPart.RUNS,
    "an over without 6 legal balls": FaultyPart.BALLS,
    "more than 10 wickets": FaultyPart.WICKETS,
    "unknown names": FaultyPart.TEAMS,
}

# The order matters. After a missing or a repeated ball, the next batter looks wrong too.
_LAWS = {
    Measure.LEGAL_BALLS: FaultyPart.BALLS,
    Measure.SWAPS_WITHOUT_RUN: FaultyPart.RUNS,
    Measure.STAYS_AFTER_WICKET: FaultyPart.WICKETS,
}


def always_retrain() -> DirectAnswer:
    return _answer(Cause.GAME_CHANGED, FaultyPart.NONE)


def fixed_rules(case: Case, tolerance: float) -> DirectAnswer:
    """The rules look only at part B. A league knows its teams and grounds, so no name is new."""
    names = set(case.innings[["batting_team", "bowling_team", "venue"]].stack())
    innings = case.innings[case.innings["period"] == "B"]
    balls = case.balls[case.balls["match"].isin(innings["match"])]
    rules = broken_rules(Matches(innings, balls), names, tolerance)
    part = _PART_OF_RULE[rules[0]] if rules else FaultyPart.NONE
    return _answer(cause_from_rules(rules), part)


def cricket_laws(case: Case) -> DirectAnswer:
    """The same differences that the agents see, and the right conclusions from them.

    With wrong data, only the final totals can show that the game changed too.
    """
    moved = clear_differences(case)
    broken = [part for measure, part in _LAWS.items() if measure in moved]
    signs = {Measure.TOTAL} if broken else {Measure.TOTAL, Measure.PREDICTION_ERROR}
    if moved & signs:
        cause = Cause.BOTH if broken else Cause.GAME_CHANGED
    else:
        cause = Cause.DATA_BROKE if broken else Cause.NOT_SURE
    return _answer(cause, broken[0] if broken else FaultyPart.NONE)


def clear_differences(case: Case) -> set[Measure]:
    """The measures that clearly differ between part A and part B."""
    table = measure_matches(case.innings, case.balls)
    in_a = case.innings.set_index("match")["period"].eq("A").loc[table.index]
    return {
        one for one in Measure if difference(table.loc[in_a, one], table.loc[~in_a, one]).is_clear
    }


def simple_records(cases: Iterable[Case], tolerance: float) -> list[dict[str, Any]]:
    """All these answers, in the form of agent runs. So they are scored in the same way."""
    records = []
    for case in cases:
        answers = {
            "always_retrain": always_retrain(),
            "fixed_rules": fixed_rules(case, tolerance),
            "cricket_laws": cricket_laws(case),
        }
        for name, answer in answers.items():
            run = AgentRun(case.case_id, Label(LabelKind.HIDDEN), name, NO_LLM, answer=answer)
            records.append({"setup": "-", **as_record(run)})
    return records


def _answer(cause: Cause, part: FaultyPart) -> DirectAnswer:
    return DirectAnswer("", cause, part, RIGHT_ACTIONS.get(cause, Action.ASK_HUMAN), ())

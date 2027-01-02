"""Stage 2: the guided agent and one prompt, with checks that an LLM has written before any case.

Only the checks are different. The questions, their order and all texts are those of the split agent
in `configs/agent.yaml`. Of our measures, only the columns of the innings table are left. All others
are replaced by the rules of the LLM:
    a small question for every rule that clearly differs in B -> data -> game -> action

One prompt also keeps its old text and its form for the answer. It gets the same table with the same
checks in its message. So the two differ only in how they ask.

An LLM can write many rules, and most of them are never broken in a case. `rules_to_show` leaves
these out, and also rules that count the same. So the agent reads a short table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, get_type_hints

import pandas as pd

from whyfail.application.agent_checks import CHECKS, GROUPS, MAX_ROWS, Checks, Clue
from whyfail.application.agent_questions import (
    AgentKind,
    Question,
    questions_for,
)
from whyfail.application.agent_run import SAVED, AgentRun, CallRecord
from whyfail.application.agent_steps import (
    AgentSettings,
    AgentState,
    AgentSteps,
    _skip_data_question,
    everything_said,
)
from whyfail.application.function_specs import parameters
from whyfail.application.ports import ChatModel, FunctionCall, FunctionSpec
from whyfail.application.write_rules import NOT_FOR_RULES, Rule, RuleRunner
from whyfail.domain.cases import Case
from whyfail.domain.diagnosis import MOST_EVIDENCE
from whyfail.domain.intervals import difference
from whyfail.domain.labels import Label
from whyfail.domain.measures import MEANINGS, Measure

# These are columns of the innings table, or the difference of two of them. So they are no checks.
COLUMNS = (
    Measure.TOTAL,
    Measure.PREDICTED,
    Measure.PREDICTION_ERROR,
    Measure.RUNS,
    Measure.WICKETS,
)
_WORST = set(COLUMNS)  # `worst_matches` shows all of them
_MOST_RULES = MAX_ROWS - len(COLUMNS)  # a longer table would be cut off


class OwnAgent(StrEnum):
    """The name in the logs and in the plan."""

    SPLIT = "split_own_checks"
    ONE_PROMPT = "one_prompt_own_checks"


_LIKE = {OwnAgent.SPLIT: AgentKind.SPLIT, OwnAgent.ONE_PROMPT: AgentKind.ONE_PROMPT}


class OwnMeasure(str):
    """The name of a rule. It can stand wherever the old code has a `Measure`."""

    @property
    def value(self) -> str:
        return str(self)


def rules_to_show(counts: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    """The rules that say something about this case, the largest difference between A and B first.

    `counts` has one column for each rule, and `period` is A or B for each match.
    """
    broken = counts.loc[:, counts.gt(0).any()]
    broken = broken.loc[:, ~broken.T.duplicated()]
    by_period = broken.groupby(period.loc[broken.index])
    size = by_period.mean().diff().iloc[-1].abs() / broken.std()
    return broken[size.sort_values(ascending=False, kind="stable").index[:_MOST_RULES]]


class OwnChecks(Checks):
    """The old checks, but they show the rules of the LLM in the place of our measures.

    `left_out`: so many more rules are not in `broken`, because of `rules_to_show`.
    """

    def __init__(
        self,
        case: Case,
        broken: pd.DataFrame,
        measures: Sequence[Measure | OwnMeasure] = (),
        left_out: int = 0,
    ) -> None:
        self._left_out = left_out
        self._broken = broken.rename(columns=OwnMeasure)
        self._rules = tuple(OwnMeasure(name) for name in broken)
        super().__init__(case, tuple(measures) or (*COLUMNS, *self._rules))
        self._measures = self._measures[list(COLUMNS)].join(self._broken)

    def only(self, measures: Sequence[Measure]) -> OwnChecks:
        """The rules are counted from the balls. So they stay only if the balls are right."""
        rules = self._rules if Measure.RUNS in measures else ()
        return OwnChecks(self._case, self._broken, (*(m for m in COLUMNS if m in measures), *rules))

    def clues(self) -> list[Clue]:
        return [
            Clue(rule, _short(in_a.mean()), _short(in_b.mean()))
            for rule, in_a, in_b in self._values(self._rules)
            if difference(in_a, in_b).is_clear
        ]

    def _compare_periods(self, measure: str | None = None) -> str:
        text = super()._compare_periods(measure)
        if measure or len(self.measures) < len(COLUMNS) + len(self._rules):
            return text
        text = text.replace("The measures that are still right", "All measures", 1)
        if not self._left_out:
            return text
        return f"{text}\n({self._left_out} more checks say nothing new, so they are not shown)"


@dataclass(frozen=True)
class OwnQuestion(Question):
    """The same question. The names of the rules are the choices for the evidence."""

    measures: tuple[str, ...] = ()

    @property
    def functions(self) -> tuple[FunctionSpec, ...]:
        *checks, submit = super().functions
        values = submit.parameters["properties"]
        if "evidence" not in values:
            return (*checks, submit)
        items = {**values["evidence"]["items"], "enum": list(self.measures)}
        values = {**values, "evidence": {**values["evidence"], "items": items}}
        return (*checks, replace(submit, parameters={**submit.parameters, "properties": values}))


class OwnCheckSteps(AgentSteps):
    """The steps of the split agent or of one prompt, with the rules of an LLM."""

    def __init__(
        self,
        agent: OwnAgent,
        chat: ChatModel,
        settings: AgentSettings,
        seasons: Sequence[str],
        rules: Sequence[Rule],
        runner: RuleRunner,
    ) -> None:
        super().__init__(_LIKE[agent], chat, settings, seasons)
        self._agent = agent
        self._rules = tuple(rules)
        self._runner = runner
        self._meanings = own_meanings(rules)

    def begin(self, case: Case, label: Label) -> AgentState:
        """Run all rules on this case. A rule that does not work here is left out, and logged."""
        innings = case.innings.drop(columns=NOT_FOR_RULES)
        counts = self._runner.count(self._rules, innings, case.balls)
        shown = rules_to_show(counts.table, case.innings.set_index("match")["period"])
        checks = OwnChecks(case, shown, left_out=counts.table.shape[1] - shown.shape[1])
        problems = tuple(
            CallRecord(name, {}, f"This rule does not work here: {error}", None, "program")
            for name, error in counts.errors.items()
        )
        alert = self._alert(case, label)
        run = AgentRun(case.case_id, label, self._agent, self._chat.name, alert, problems)
        if self._agent is OwnAgent.ONE_PROMPT:
            table = f"Check 1. {checks.run('compare_periods', {}, CHECKS)}"
            done = CallRecord("compare_periods", {}, table, 1, "program")
            run = replace(run, calls=(*problems, done))
            return AgentState(run, checks, questions_for(self.kind, []))
        questions = own_questions(checks.clues(), checks.measures)
        return _skip_data_question(AgentState(run, checks, questions))

    def _submit(self, call: FunctionCall, state: AgentState) -> tuple[AgentState, str]:
        """The old code knows only our measures. So it gets no evidence and no checks.

        The evidence of one prompt is the number of the table, so the old code can read it.
        """
        if self._agent is OwnAgent.ONE_PROMPT:
            return super()._submit(call, state)
        bare = replace(state, run=replace(state.run, calls=()))
        without = replace(call, arguments={**call.arguments, "evidence": []})
        new, result = super()._submit(without, bare)
        if result != SAVED or state.answered:
            return state, result
        question, reports = state.questions[0], new.run.reports
        if "evidence" in get_type_hints(question.form):
            try:
                evidence = self._read_evidence(call.arguments.get("evidence"), state)
            except ValueError as error:
                return state, f"Not saved: {error}"
            report = replace(reports[question.name], evidence=evidence)
            reports = {**reports, question.name: report}
        return replace(new, run=replace(new.run, calls=state.run.calls, reports=reports)), SAVED

    def _read_evidence(self, value: object, state: AgentState) -> tuple[str, ...]:
        """The same rules as for the split agent: at most 3 names, and only what it has seen."""
        names = state.questions[0].measures
        if not isinstance(value, list | tuple):
            raise ValueError(f"evidence must be a list of measures. Got: {value!r}")
        if unknown := [one for one in value if one not in names]:
            raise ValueError(f"evidence must be names of measures. Got: {unknown[0]!r}")
        chosen = tuple(dict.fromkeys(str(one) for one in value))
        if len(chosen) > MOST_EVIDENCE:
            raise ValueError(f"evidence can have at most {MOST_EVIDENCE} measures. Choose the best")
        seen: set[str] = set()
        for check in state.run.checks:
            if measure := check.arguments.get("measure"):
                seen.add(measure)
            elif check.function == "compare_periods":
                seen |= set(names)
            elif check.function == "worst_matches":
                seen |= _WORST
        if unseen := [one for one in chosen if one not in seen]:
            raise ValueError(
                f"no check has shown {', '.join(unseen)}. Run one first, or leave it out"
            )
        return chosen


def own_meanings(rules: Sequence[Rule]) -> dict[str, str]:
    """What an agent reads about every measure. The LLM wrote the texts of its own rules."""
    return {
        **{name: MEANINGS[name] for name in COLUMNS},
        **{OwnMeasure(rule.name): rule.counts for rule in rules},
    }


def own_questions(clues: Sequence[Clue], names: Sequence[str]) -> tuple[OwnQuestion, ...]:
    """The questions of the split agent. `compare_groups` offers the new names."""
    questions = []
    for old in questions_for(AgentKind.SPLIT, clues):
        checks = tuple(_with_names(one, names) for one in old.checks)
        questions.append(OwnQuestion(old.name, old.form, checks, old.clue, tuple(names)))
    return tuple(questions)


def everything_said_with(
    agent: OwnAgent, rules: Sequence[Rule], settings: AgentSettings
) -> dict[str, Any]:
    """All texts and limits of the agent, and all rules. If one changes, old runs are out."""
    said = everything_said(_LIKE[agent], settings)
    return {**said, "rules": [vars(rule) for rule in rules]}


def _with_names(check: FunctionSpec, names: Sequence[str]) -> FunctionSpec:
    if "measure" not in check.parameters["properties"]:
        return check
    return replace(check, parameters=parameters(group=tuple(GROUPS), measure=tuple(names)))


def _short(value: float) -> str:
    """At most 2 decimals, and none if they are 0."""
    return f"{round(float(value), 2) + 0.0:.2f}".rstrip("0").rstrip(".")

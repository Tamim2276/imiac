"""Stage 2: an LLM writes its own checks for the data, before it sees any case.

It gets the columns with their meaning and a few old matches, and sends one rule after the other.
Every rule has a small function, which counts how often a match breaks it. The program runs the
function on old matches with right data. If too many of them break the rule, then the rule is wrong,
and it is thrown away.

The LLM does this in several sessions, and each one shows other old matches. `join_sessions` puts
all good rules together.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
import pandas as pd

from whyfail.application.function_specs import parameters
from whyfail.application.leagues import League
from whyfail.application.ports import (
    ChatModel,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    RunStats,
)
from whyfail.domain.hidden_names import hide_names
from whyfail.domain.measures import Measure

SUBMIT_RULE = "submit_rule"
FIELDS = ("name", "group", "rule", "counts", "code")
# The LLM must not think that it can use the prediction or the period of a case.
NOT_FOR_RULES = ["predicted", "period"]
REPEATED = "the same code came before"
FULL = "there are enough good rules from this group"
_MOST_SILENT_REPLIES = 4  # in a row. The first one is the plan that we ask for


@dataclass(frozen=True)
class Rule:
    """`counts` says what `code` counts in one match. An agent reads it later."""

    name: str
    group: str
    rule: str
    counts: str
    code: str


@dataclass(frozen=True)
class TestedRule:
    """`share`: how many normal matches break the rule. `problem` is empty if it stays."""

    rule: Rule
    kept: bool
    share: float | None
    problem: str = ""


@dataclass(frozen=True)
class WritingTexts:
    system: str
    task: str
    kept: str
    broken: str
    error: str
    sent_before: str
    full: str
    progress: str
    reminder: str
    fields: Mapping[str, str]


@dataclass(frozen=True)
class WritingSettings:
    """`wanted`: so many good rules from each group. `groups` has a description for each one.

    Every one of the `columns` must be in a good rule from one of the `compare_groups`.
    """

    wanted: int
    groups: Mapping[str, str]
    compare_groups: Sequence[str]
    columns: Sequence[str]
    most_tries: int
    largest_share: float
    texts: WritingTexts

    def task(self, examples: Sequence[str]) -> str:
        return self.texts.task.strip().format(
            number=len(examples),
            examples="\n\n".join(examples),
            wanted=self.wanted,
            most_tries=self.most_tries,
            largest_share=self.largest_share,
            groups="\n".join(f"- {name}: {text}" for name, text in self.groups.items()),
            compare_groups=" or ".join(self.compare_groups),
        )

    @property
    def function(self) -> FunctionSpec:
        fields = {
            name: {"type": "string", "description": self.texts.fields[name]} for name in FIELDS
        }
        fields["group"]["enum"] = list(self.groups)
        return FunctionSpec(SUBMIT_RULE, "Send one rule with its code.", parameters(**fields))


@dataclass(frozen=True, eq=False)
class Counts:
    """One row for each match and one column for each rule. `errors`: rules that do not work."""

    table: pd.DataFrame
    errors: Mapping[str, str]


class RuleRunner(Protocol):
    """Runs the code of an LLM in a closed box."""

    def count(self, rules: Sequence[Rule], innings: pd.DataFrame, balls: pd.DataFrame) -> Counts:
        """How often does every match break every rule?"""


def choose_normal_matches(
    leagues: Mapping[str, League], old_models: Mapping[str, Sequence[int]], each: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random matches from the training years of the old models. The names are hidden."""
    rng = np.random.default_rng(seed)
    innings, balls = [], []
    for name, league in leagues.items():
        every = league.matches.innings
        old = every[every["season"].between(*old_models[name])]
        chosen = old.iloc[np.sort(rng.permutation(len(old))[:each])]
        innings.append(chosen)
        balls.append(league.matches.balls[league.matches.balls["match"].isin(chosen["match"])])
    without = dict.fromkeys(NOT_FOR_RULES, 0)
    shown, shown_balls = hide_names(pd.concat(innings).assign(**without), pd.concat(balls), seed)
    return shown.drop(columns=NOT_FOR_RULES), shown_balls


def show_examples(
    innings: pd.DataFrame, balls: pd.DataFrame, number: int, session: int, seed: int
) -> list[str]:
    """Some of the old matches as text. Every session gets other ones."""
    order = np.random.default_rng(seed).permutation(len(innings))
    texts = []
    for at in order[(session - 1) * number : session * number]:
        match = innings.iloc[at]
        of_match = balls[balls["match"] == match["match"]].drop(columns="match")
        values = ", ".join(f"{name}: {value}" for name, value in match.items())
        table = of_match.to_csv(index=False, lineterminator="\n").strip()
        texts.append(f"match = {values}\nballs =\n{table}")
    return texts


def join_sessions(sessions: Sequence[Sequence[TestedRule]]) -> list[Rule]:
    """All rules that stayed. The same code counts once, and every name must be different."""
    rules: dict[str, Rule] = {}
    names: set[str] = set()
    for tested in sessions:
        for one in tested:
            if one.kept and one.rule.code not in rules:
                rules[one.rule.code] = replace(one.rule, name=_new_name(one.rule.name, names))
                names.add(rules[one.rule.code].name)
    return list(rules.values())


def write_rules(
    chat: ChatModel,
    settings: WritingSettings,
    runner: RuleRunner,
    innings: pd.DataFrame,
    balls: pd.DataFrame,
    examples: Sequence[str] = (),
    on_tested: Callable[[TestedRule], None] = lambda _one: None,
) -> tuple[list[TestedRule], RunStats]:
    """One session with the LLM. The list has all rules, also the ones that were thrown away.

    `on_tested` gets every rule at once, to show that the session goes on.
    """
    tested: list[TestedRule] = []
    silent = 0
    chat.start(settings.texts.system.strip(), [settings.function])
    try:
        reply = chat.send(settings.task(examples))
        while not _is_finished(tested, settings) and silent < _MOST_SILENT_REPLIES:
            if not reply.calls:
                silent += 1
                reply = chat.send(settings.texts.reminder)
                continue
            silent, results = 0, []
            for call in reply.calls:
                if not _is_finished(tested, settings):
                    tested.append(_test(call, tested, settings, runner, innings, balls))
                    on_tested(tested[-1])
                answer = _describe(tested, settings)
                results.append(FunctionResult(call.id, call.name, answer))
            if not _is_finished(tested, settings):
                reply = chat.send_results(results)
    finally:
        stats = chat.close()
    return tested, stats


def _is_finished(tested: Sequence[TestedRule], settings: WritingSettings) -> bool:
    kept = _count_kept(tested, settings)
    enough = min(kept.values()) >= settings.wanted and not _unused(tested, settings)
    return enough or len(tested) >= settings.most_tries


def _count_kept(tested: Sequence[TestedRule], settings: WritingSettings) -> dict[str, int]:
    groups = [one.rule.group for one in tested if one.kept]
    return {group: groups.count(group) for group in settings.groups}


def _unused(tested: Sequence[TestedRule], settings: WritingSettings) -> list[str]:
    """The columns that no good comparing rule reads yet."""
    good = [one.rule for one in tested if one.kept and one.rule.group in settings.compare_groups]
    return [name for name in settings.columns if not any(_reads(rule, name) for rule in good)]


def _reads(rule: Rule, column: str) -> bool:
    return bool(re.search(rf"""["']{column}["']|\.{column}\b""", rule.code))


def _test(
    call: FunctionCall,
    before: Sequence[TestedRule],
    settings: WritingSettings,
    runner: RuleRunner,
    innings: pd.DataFrame,
    balls: pd.DataFrame,
) -> TestedRule:
    used = {*Measure, *(one.rule.name for one in before if one.kept)}
    rule = _read_rule(call.arguments, used)
    if missing := [name for name in FIELDS if not getattr(rule, name)]:
        return TestedRule(rule, False, None, f"missing: {', '.join(missing)}")
    if rule.code in [one.rule.code for one in before]:
        return TestedRule(rule, False, None, REPEATED)
    if rule.group not in settings.groups:
        return TestedRule(rule, False, None, f"group must be one of: {', '.join(settings.groups)}")
    is_new = rule.group in settings.compare_groups and any(
        _reads(rule, name) for name in _unused(before, settings)
    )
    if _count_kept(before, settings)[rule.group] >= settings.wanted and not is_new:
        return TestedRule(rule, False, None, FULL)
    counts = runner.count([rule], innings, balls)
    if rule.name in counts.errors:
        return TestedRule(rule, False, None, counts.errors[rule.name])
    share = float((counts.table[rule.name] > 0).mean())
    kept = share <= settings.largest_share
    return TestedRule(rule, kept, share, "" if kept else "too many normal matches break it")


def _read_rule(arguments: Mapping[str, Any], used: set[str]) -> Rule:
    """A name must be new, because it becomes a column. So a second one gets a number."""
    rule = Rule(**{name: str(arguments.get(name) or "").strip() for name in FIELDS})
    return replace(rule, name=_new_name(re.sub(r"[^a-z0-9]+", "_", rule.name.lower()), used))


def _new_name(name: str, used: set[str]) -> str:
    name = name.strip("_")
    new, number = name, 2
    while new in used:
        new, number = f"{name}_{number}", number + 1
    return new


def _describe(tested: Sequence[TestedRule], settings: WritingSettings) -> str:
    """What the LLM hears about its last rule."""
    last, texts = tested[-1], settings.texts
    kept = _count_kept(tested, settings)
    progress = texts.progress.format(
        kept=", ".join(f"{group} {number} of {settings.wanted}" for group, number in kept.items()),
        unused=", ".join(_unused(tested, settings)) or "none",
        left=settings.most_tries - len(tested),
    )
    if last.problem == REPEATED:
        return texts.sent_before.format(progress=progress)
    if last.problem == FULL:
        return texts.full.format(group=last.rule.group, progress=progress)
    if last.share is None:
        return texts.error.format(error=last.problem, progress=progress)
    text = texts.kept if last.kept else texts.broken
    return text.format(share=last.share, progress=progress)

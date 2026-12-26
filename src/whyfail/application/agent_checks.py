"""The five checks that an agent can run on a case.

Every check returns a short table as text. It shows numbers, and never says what they mean:
the agent must notice by itself that something is wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from whyfail.application.function_specs import parameters
from whyfail.application.ports import FunctionSpec
from whyfail.domain.cases import Case
from whyfail.domain.measures import Measure, measure_matches

MAX_ROWS = 30
WORST_MATCHES = 10
PERIODS = ("A", "B")
OVERS = ("1-2", "3-4", "5-6", "7-8", "9-10")
GROUPS = {"team": "batting_team", "venue": "venue"}
BALL_COLUMNS = ("ball", "runs", "extras", "legal", "wicket")
INNINGS_COLUMNS = ("batting_team", "bowling_team", "venue")

CHECKS = (
    FunctionSpec(
        "look_at_balls",
        "Show every ball of two overs of one match.",
        parameters(match="string", overs=OVERS),
    ),
    FunctionSpec(
        "summarise_column",
        "Show how often each value of one column occurs, in period A and in period B."
        " `ball` is the number of the ball in its over.",
        parameters(column=(*BALL_COLUMNS, *INNINGS_COLUMNS)),
    ),
    FunctionSpec(
        "compare_periods",
        "Compare one measure in period A and in period B."
        " Shows the average of all matches, the spread (standard deviation), the lowest and the"
        " highest value.",
        parameters(measure=tuple(Measure)),
    ),
    FunctionSpec(
        "compare_groups",
        "Compare the average of one measure for every batting team or every venue, in period A"
        " and in period B.",
        parameters(group=tuple(GROUPS), measure=tuple(Measure)),
    ),
    FunctionSpec(
        "worst_matches",
        f"List the {WORST_MATCHES} matches of one period with the largest prediction errors.",
        parameters(period=PERIODS),
    ),
)
CHECK_NAMES = tuple(check.name for check in CHECKS)


class Checks:
    """The checks for one case. A wrong name or argument raises a ValueError with advice."""

    def __init__(self, case: Case) -> None:
        self._innings = case.innings.set_index("match")
        self._balls = case.balls
        self._measures = measure_matches(case.innings, case.balls)
        self._checks: dict[str, Callable[..., str]] = {
            "look_at_balls": self._look_at_balls,
            "summarise_column": self._summarise_column,
            "compare_periods": self._compare_periods,
            "compare_groups": self._compare_groups,
            "worst_matches": self._worst_matches,
        }

    def run(self, name: str, arguments: Mapping[str, Any]) -> str:
        spec = next((check for check in CHECKS if check.name == name), None)
        if spec is None:
            raise ValueError(f"there is no function {name}. Use one of: {', '.join(CHECK_NAMES)}")
        values = {
            parameter: _read(parameter, arguments.get(parameter), schema)
            for parameter, schema in spec.parameters["properties"].items()
        }
        return self._checks[name](**values)

    def _look_at_balls(self, match: str, overs: str) -> str:
        if match not in self._innings.index:
            codes = self._innings.index
            raise ValueError(f"match must be a code from {codes[0]} to {codes[-1]}. Got: {match}")
        first, last = (int(over) for over in overs.split("-"))
        balls = self._balls
        chosen = balls[balls["match"].eq(match) & balls["over"].between(first, last)]
        title = f"{match}, period {self._innings.loc[match, 'period']}, overs {overs}"
        return _as_text(title, chosen.drop(columns="match"))

    def _summarise_column(self, column: str) -> str:
        in_balls = column in BALL_COLUMNS
        table = self._balls if in_balls else self._innings.reset_index()
        rows = "balls" if in_balls else "matches"
        counts = pd.crosstab(table[column], table["match"].map(self._innings["period"]))
        shown = pd.DataFrame({column: counts.index})
        for period in PERIODS:
            shown[f"{rows} in {period}"] = counts[period].to_numpy()
            share = 100 * counts[period] / counts[period].sum()
            shown[f"share in {period}"] = [f"{value:.1f}%" for value in share]
        return _as_text(f"{column}, how often each value occurs", shown)

    def _compare_periods(self, measure: str) -> str:
        table = self._by_period(measure).agg(["size", "mean", "std", "min", "max"])
        table.columns = ["matches", "average", "spread", "lowest", "highest"]
        return _as_text(f"{measure}, one value for each match", table.reset_index())

    def _compare_groups(self, group: str, measure: str) -> str:
        names = self._innings[GROUPS[group]].rename(group)
        by_group = self._by_period(measure, names)
        size, average = (by_group.agg(kind).unstack("period") for kind in ("size", "mean"))
        shown = pd.DataFrame({group: size.index})
        for period in PERIODS:
            shown[f"matches in {period}"] = size[period].fillna(0).astype(int).to_numpy()
            shown[f"average in {period}"] = average[period].to_numpy()
        return _as_text(f"{measure} for each {group}, average of its matches", shown)

    def _worst_matches(self, period: str) -> str:
        columns = [*GROUPS.values(), "runs_10", "wickets_10", "predicted", "total"]
        table = self._innings.loc[self._innings["period"] == period, columns]
        table = table.assign(prediction_error=self._measures[Measure.PREDICTION_ERROR])
        order = table["prediction_error"].abs().sort_values(ascending=False, kind="stable").index
        worst = table.loc[order].head(WORST_MATCHES).reset_index()
        return _as_text(f"The matches of period {period} with the largest prediction errors", worst)

    def _by_period(self, measure: str, *groups: pd.Series) -> pd.api.typing.SeriesGroupBy:
        values = self._measures[measure].loc[self._innings.index]
        return values.groupby([*groups, self._innings["period"]])


def _read(name: str, value: object, schema: Mapping[str, Any]) -> str:
    """A choice must be exactly one of the offered values."""
    options: Sequence[str] = schema.get("enum", ())
    if options and value not in options:
        raise ValueError(f"{name} must be one of: {', '.join(options)}. Got: {value!r}")
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a text. Got: {value!r}")
    return value


def _as_text(title: str, table: pd.DataFrame) -> str:
    lines = [title, " | ".join(table.columns)]
    for row in table.head(MAX_ROWS).itertuples(index=False):
        lines.append(" | ".join(_show(value) for value in row))
    if len(table) > MAX_ROWS:
        lines.append(f"({len(table) - MAX_ROWS} more rows are not shown)")
    return "\n".join(lines)


def _show(value: object) -> str:
    """At most 2 decimals, and none if they are 0."""
    if isinstance(value, bool | np.bool_):
        return "yes" if value else "no"
    if isinstance(value, float | np.floating):
        if np.isnan(value):
            return "-"
        return f"{round(float(value), 2) + 0.0:.2f}".rstrip("0").rstrip(".")
    return str(value)

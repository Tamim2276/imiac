"""The five checks that an agent can run on a case.

Every check returns a short table as text. It shows numbers, and never says what they mean:
the agent must notice by itself that something is wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from whyfail.application.function_specs import parameters
from whyfail.application.ports import FunctionSpec
from whyfail.domain.cases import Case
from whyfail.domain.intervals import difference
from whyfail.domain.measures import MEANINGS, OF_THE_BALLS, Measure, measure_matches

MAX_ROWS = 30
WORST_MATCHES = 10
PERIODS = ("A", "B")
OVERS = ("1-2", "3-4", "5-6", "7-8", "9-10")
GROUPS = {"team": "batting_team", "venue": "venue"}
BALL_COLUMNS = ("ball", "runs", "extras", "legal", "wicket")
INNINGS_COLUMNS = ("batting_team", "bowling_team", "venue")

# The normal agent keeps the measures of Day 6 with their descriptions, without the newest one.
MEANINGS_OF_DAY_6 = {
    **MEANINGS,
    Measure.LEGAL_BALLS: "balls in the first 10 overs, without wides and no-balls",
    Measure.SWAPS_WITHOUT_RUN: (
        "how often the batter changed from one ball to the next ball of the same over,"
        " although there was no run and no wicket"
    ),
}
del MEANINGS_OF_DAY_6[Measure.STAYS_AFTER_WICKET]
MEASURES_OF_DAY_6 = tuple(MEANINGS_OF_DAY_6)


def _describe_checks(
    compare_periods: FunctionSpec, measures: Sequence[Measure]
) -> tuple[FunctionSpec, ...]:
    return (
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
        compare_periods,
        FunctionSpec(
            "compare_groups",
            "Compare the average of one measure for every batting team or every venue, in period A"
            " and in period B.",
            parameters(group=tuple(GROUPS), measure=tuple(measures)),
        ),
        FunctionSpec(
            "worst_matches",
            f"List the {WORST_MATCHES} matches of one period with the largest prediction errors.",
            parameters(period=PERIODS),
        ),
    )


CHECKS = _describe_checks(
    FunctionSpec(
        "compare_periods",
        "Compare period A and period B: one line for each measure. Shows the averages of all"
        " matches, the difference (B minus A), and its 95% range. The difference is clear if this"
        " range does not include 0. Otherwise it can be just luck.",
        parameters(),
    ),
    tuple(Measure),
)
# Here, `compare_periods` shows only one measure at a time.
CHECKS_OF_DAY_6 = _describe_checks(
    FunctionSpec(
        "compare_periods",
        "Compare one measure in period A and in period B."
        " Shows the average of all matches, the spread (standard deviation), the lowest and the"
        " highest value.",
        parameters(measure=MEASURES_OF_DAY_6),
    ),
    MEASURES_OF_DAY_6,
)

# The other checks show columns of the data, and no measures.
_MEASURES_IN = {
    "compare_periods": tuple(Measure),
    "worst_matches": (
        Measure.RUNS,
        Measure.WICKETS,
        Measure.PREDICTED,
        Measure.TOTAL,
        Measure.PREDICTION_ERROR,
    ),
}


def measures_in(name: str, arguments: Mapping[str, Any]) -> set[Measure]:
    """The measures that the result of a check shows."""
    if measure := arguments.get("measure"):
        return {Measure(measure)}
    return set(_MEASURES_IN.get(name, ()))


@dataclass(frozen=True)
class Clue:
    """A measure of the recorded balls that clearly differs, with its average in both periods."""

    measure: Measure
    in_a: str
    in_b: str

    def __str__(self) -> str:
        return f"{self.measure}: {self.in_a} in A, {self.in_b} in B"


class Checks:
    """The checks for one case. A wrong name or argument raises a ValueError with advice.

    `measures` are the ones that the comparisons may show.
    """

    def __init__(self, case: Case, measures: Sequence[Measure] = tuple(Measure)) -> None:
        self.measures = tuple(measures)
        self._case = case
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

    def only(self, measures: Sequence[Measure]) -> Checks:
        """The same checks, but they show no other measures than these."""
        return Checks(self._case, measures)

    def run(
        self, name: str, arguments: Mapping[str, Any], offered: Sequence[FunctionSpec] = CHECKS
    ) -> str:
        spec = next((check for check in offered if check.name == name), None)
        if spec is None:
            names = ", ".join(check.name for check in offered)
            raise ValueError(f"there is no function {name}. Use one of: {names}")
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

    def _compare_periods(self, measure: str | None = None) -> str:
        """All measures at once, or only one with more numbers."""
        if measure:
            table = self._by_period(measure).agg(["size", "mean", "std", "min", "max"])
            table.columns = ["matches", "average", "spread", "lowest", "highest"]
            return _as_text(f"{measure}, one value for each match", table.reset_index())
        rows = []
        for one, in_a, in_b in self._values(self.measures):
            moved = difference(in_a, in_b)
            row = {
                "measure": one.value,
                "average in A": in_a.mean(),
                "average in B": in_b.mean(),
                "difference": moved.average,
                "95% range": f"{_show(moved.low)} to {_show(moved.high)}",
                "clear difference": moved.is_clear,
            }
            rows.append(row)
        kind = "All measures" if len(rows) == len(Measure) else "The measures that are still right"
        return _as_text(f"{kind}, one value for each match", pd.DataFrame(rows))

    def clues(self) -> list[Clue]:
        """The measures of the recorded balls that clearly moved. Nobody says yet if it is bad."""
        return [
            Clue(measure, _show(in_a.mean()), _show(in_b.mean()))
            for measure, in_a, in_b in self._values(OF_THE_BALLS)
            if difference(in_a, in_b).is_clear
        ]

    def _values(
        self, measures: Iterable[Measure]
    ) -> Iterator[tuple[Measure, pd.Series, pd.Series]]:
        """The values of all matches in period A, and in period B."""
        for measure in measures:
            in_a, in_b = (self._by_period(measure).get_group((period,)) for period in PERIODS)
            yield measure, in_a, in_b

    def _compare_groups(self, group: str, measure: str) -> str:
        if measure not in self.measures:
            names = ", ".join(self.measures)
            raise ValueError(f"{measure} needs the wrong data. Use one of: {names}")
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

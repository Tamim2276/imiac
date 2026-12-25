"""Does the score model get worse over time? Compare an old model with a fresh one.

Both predict the same matches. The old model learned from old seasons only. The fresh model
is trained again before every season, on the seasons just before it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from whyfail.application.ports import ScoreModel, Tracker
from whyfail.application.score_errors import find_errors, learn
from whyfail.domain.intervals import mean_interval


@dataclass(frozen=True)
class DriftTest:
    """The old model learns from `first_season` to `old_until`. All later seasons are tested."""

    league: str
    first_season: int
    old_until: int


def measure_drift(
    matches: pd.DataFrame,
    test: DriftTest,
    model: ScoreModel,
    fresh_seasons: int,
    rule_change: int,
    seed: int,
) -> pd.DataFrame:
    """One row for every tested season, then one for all seasons before and after a rule change.

    The column `period` says which kind of row it is: "season", "before" or "after".
    """
    errors = errors_of_both(matches, test, model, fresh_seasons)
    rows = [
        {
            "league": test.league,
            "model": model.name,
            "old_until": test.old_until,
            "period": period,
            "season": season,
            **summarise(part, seed),
        }
        for period, season, part in _periods(errors, rule_change)
    ]
    return pd.DataFrame(rows)


def errors_of_both(
    matches: pd.DataFrame, test: DriftTest, model: ScoreModel, fresh_seasons: int
) -> pd.DataFrame:
    """The errors of the old and the fresh model in every tested match."""
    league = matches[(matches["league"] == test.league) & (matches["season"] >= test.first_season)]
    seasons = sorted(league["season"].unique())
    old = learn(league[league["season"] <= test.old_until], model)
    parts = []
    for season in (s for s in seasons if s > test.old_until):
        just_before = [s for s in seasons if s < season][-fresh_seasons:]
        fresh = learn(league[league["season"].isin(just_before)], model)
        tested = league[league["season"] == season]
        errors = {"old": find_errors(tested, old), "fresh": find_errors(tested, fresh)}
        parts.append(pd.DataFrame({"season": season, **errors}))
    return pd.concat(parts)


def summarise(errors: pd.DataFrame, seed: int) -> dict[str, float]:
    """The average error, its direction, and how much worse the old model is.

    The direction is the average of the errors with their sign. Luck in single matches cancels
    out there, so it shows a small change much better than the average error does.
    """
    worse = errors["old"].abs() - errors["fresh"].abs()
    return {
        "matches": len(errors),
        "old_error": errors["old"].abs().mean(),
        "fresh_error": errors["fresh"].abs().mean(),
        **_mean_with_interval("worse_by", worse, seed),
        **_mean_with_interval("old_direction", errors["old"], seed),
        **_mean_with_interval("fresh_direction", errors["fresh"], seed),
    }


def clearly_worse(table: pd.DataFrame) -> list[str]:
    """Seasons where the average error of the old model is surely larger."""
    return table.loc[(table["period"] == "season") & (table["worse_by_low"] > 0), "season"].tolist()


def clearly_off(table: pd.DataFrame) -> list[str]:
    """Seasons where the old model is surely too low or too high."""
    off = (table["old_direction_low"] > 0) | (table["old_direction_high"] < 0)
    return table.loc[(table["period"] == "season") & off, "season"].tolist()


def describe_drift(table: pd.DataFrame) -> str:
    """The most important numbers as text, and the seasons that stand out."""
    shown = pd.DataFrame(
        {
            "season": table["season"],
            "matches": table["matches"],
            "old error": table["old_error"].map("{:.1f}".format),
            "fresh error": table["fresh_error"].map("{:.1f}".format),
            "old is worse by": _as_text(table, "worse_by"),
            "old direction": _as_text(table, "old_direction"),
        }
    )
    return (
        f"{shown.to_string(index=False)}\n"
        f"Average error clearly larger: {', '.join(clearly_worse(table)) or 'no season'}\n"
        f"Direction clearly off: {', '.join(clearly_off(table)) or 'no season'}"
    )


def track_drift(table: pd.DataFrame, test: DriftTest, fresh_seasons: int, tracker: Tracker) -> None:
    """Save two runs, old and fresh. Their numbers have the same names, to compare them."""
    model = table["model"].iloc[0]
    trained_on = {
        "old": f"{test.first_season}-{test.old_until}",
        "fresh": f"{fresh_seasons} seasons before",
    }
    for kind, training in trained_on.items():
        numbers, by_season = {}, {}
        for row in table.to_dict("records"):
            error, direction = row[f"{kind}_error"], row[f"{kind}_direction"]
            if row["period"] == "season":
                by_season[int(row["season"])] = {"average_error": error, "direction": direction}
            else:
                numbers[f"average_error_{row['period']}"] = error
                numbers[f"direction_{row['period']}"] = direction
        tracker.log_run(
            experiment="score-model",
            name=f"{test.league} {model} {kind} {test.old_until}",  # the page cuts longer names
            settings={"league": test.league, "model": model, "kind": kind, "trained_on": training},
            numbers=numbers,
            by_season=by_season,
        )


def _periods(errors: pd.DataFrame, rule_change: int) -> Iterator[tuple[str, str, pd.DataFrame]]:
    for season, part in errors.groupby("season"):
        yield "season", str(season), part
    after = errors["season"] >= rule_change
    for period, part in (("before", errors[~after]), ("after", errors[after])):
        if len(part):
            yield period, f"{part['season'].min()}-{part['season'].max()}", part


def _mean_with_interval(name: str, values: pd.Series, seed: int) -> dict[str, float]:
    low, high = mean_interval(values, seed)
    return {name: values.mean(), f"{name}_low": low, f"{name}_high": high}


def _as_text(table: pd.DataFrame, name: str) -> list[str]:
    columns = table[[name, f"{name}_low", f"{name}_high"]].to_numpy()
    return [f"{value:.1f} [{low:.1f}, {high:.1f}]" for value, low, high in columns]

"""Tables and text about the test cases. They never show which case has which cause."""

from __future__ import annotations

import pandas as pd

from whyfail.application.check_fix import FIXES
from whyfail.application.half_seasons import Kind
from whyfail.application.ports import Tracker


def summarise_cases(truth: pd.DataFrame) -> pd.DataFrame:
    """One row for each cause and bug. The errors are averages over the cases.

    `alert_error` is what the monitoring shows. All other errors are measured on clean matches.
    """
    rows = []
    for (cause, bug), cases in truth.groupby(["cause", "bug"]):
        rows.append(
            {
                "cause": cause,
                "bug": bug,
                "cases": len(cases),
                "ipl_cases": cases["season"].str.startswith("IPL").sum(),
                "smallest_size": cases["size"].min(),
                "largest_size": cases["size"].max(),
                "lowest_direction": cases["b_direction"].min(),
                "highest_direction": cases["b_direction"].max(),
                "alert_error": cases["b_error"].mean(),
                "no_fix_error": cases["b_clean_error"].mean(),
                **{f"{fix}_error": cases[f"{fix}_error"].mean() for fix in FIXES},
                **{f"{fix}_works": cases[f"{fix}_works"].sum() for fix in FIXES},
            }
        )
    return pd.DataFrame(rows)


def describe_cases(halves: pd.DataFrame, truth: pd.DataFrame, rejected: pd.DataFrame) -> str:
    """How many cases there are, which fixes work, and what was rejected."""
    kinds = halves["kind"].value_counts()
    counts = truth.assign(league=truth["season"].str[:3]).pivot_table(
        index="cause", columns="league", values="case", aggfunc="count", fill_value=0
    )
    works = truth.groupby("cause")[[f"{fix}_works" for fix in FIXES]].sum()
    works.columns = [f"{fix} works" for fix in FIXES]
    table = counts.assign(cases=counts.sum(axis=1)).join(works)
    lines = [
        f"Half-seasons: {', '.join(f'{kinds.get(kind, 0)} {kind}' for kind in Kind)}",
        f"\n{len(truth)} cases\n{table.to_string()}",
        f"\n{len(rejected)} rejected",
    ]
    return "\n".join([*lines, rejected.to_string(index=False)] if len(rejected) else lines)


def track_cases(
    truth: pd.DataFrame, rejected: pd.DataFrame, seed: int, name: str, tracker: Tracker
) -> None:
    """Save all cases of one set as one run."""
    numbers = {"cases": len(truth), "rejected": len(rejected)}
    for cause, cases in truth.groupby("cause"):
        numbers[f"{cause}_cases"] = len(cases)
        numbers[f"{cause}_alert_error"] = cases["b_error"].mean()
        for fix in FIXES:
            numbers[f"{cause}_{fix}_error"] = cases[f"{fix}_error"].mean()
    tracker.log_run(
        experiment="test-cases",
        name=name,
        settings={"seed": seed},
        numbers={name: float(value) for name, value in numbers.items()},
    )

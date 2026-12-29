"""Draw the figures for the paper: 3.5 inches wide, so that they fit into one IEEE column."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # draw into files, without a window
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

COLOURS = {"old": "#257de0", "fresh": "#f47230"}  # colour-blind people can tell them apart
SHIFT = {"old": -0.14, "fresh": 0.14}  # side by side, so that the intervals do not overlap
INK, QUIET, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {
    "font.size": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlesize": 7.5,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.color": QUIET,
    "ytick.color": QUIET,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,  # keep the text as text
}


def draw_drift(tables: Sequence[pd.DataFrame], rule_change: int, folder: Path) -> list[Path]:
    """One figure for each table. All use the same scales, so that they can be compared."""
    every = pd.concat(tables)
    every = every[every["period"] == "season"]
    highest_error = every[["old_error", "fresh_error"]].max().max()
    lowest = every[["old_direction_low", "fresh_direction_low"]].min().min()
    highest = every[["old_direction_high", "fresh_direction_high"]].max().max()

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in tables:
        seasons = table[table["period"] == "season"]
        league, old_until = seasons["league"].iloc[0], seasons["old_until"].iloc[0]
        with plt.rc_context(STYLE):
            figure, (top, bottom) = plt.subplots(
                2, sharex=True, figsize=(3.5, 3.0), height_ratios=[1, 1.4], layout="constrained"
            )
            top.set(title=f"{league}: average error (runs)", ylim=(0, highest_error * 1.1))
            bottom.set(title=f"{league}: direction (runs), below 0 = predicted too low")
            bottom.set_ylim(lowest - 1, highest + 1)
            _draw_errors(top, seasons)
            _draw_directions(bottom, seasons)
            for axes in (top, bottom):
                axes.title.set_horizontalalignment("left")
                axes.title.set_x(0)
                axes.axvline(rule_change - 0.5, color=QUIET, linewidth=0.8, linestyle=":")
            top.text(rule_change - 0.4, 1, "new rule in IPL", color=QUIET, fontsize=6.5)
            legend = {"ncols": 2, "frameon": False, "handlelength": 1.6, "columnspacing": 1.2}
            top.legend(loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2, **legend)
            path = folder / f"drift_{league.lower()}_{old_until}.pdf"
            # Without the date in the file, the same numbers always give the same bytes.
            figure.savefig(path, metadata={"CreationDate": None})
            plt.close(figure)
        paths.append(path)
    return paths


def draw_directions(tables: Sequence[pd.DataFrame], rule_change: int, path: Path) -> Path:
    """One panel for each league: the direction of the error in every season, on one scale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure, panels = plt.subplots(
            len(tables), sharex=True, sharey=True, figsize=(3.5, 2.9), layout="constrained"
        )
        for axes, table in zip(panels, tables, strict=True):
            _draw_directions(axes, table)
            axes.set_title(table["league"].iloc[0], loc="left")
        panels[0].axvline(rule_change - 0.5, color=QUIET, linewidth=0.8, linestyle=":")
        top = panels[0].get_ylim()[1]
        note = {"color": QUIET, "fontsize": 6.5, "va": "top"}
        panels[0].text(rule_change - 0.4, top, "new rule in IPL", **note)
        seasons = pd.concat(tables)["season"].astype(int)
        for axes in panels:
            place = {"x": seasons.min() - 0.4, "color": QUIET, "fontsize": 6, "va": "center"}
            axes.text(y=15, s="predictions too high", **place)
            axes.text(y=-15, s="predictions too low", **place)
        panels[-1].set_xticks(range(seasons.min(), seasons.max() + 1))
        figure.supylabel("predicted minus real total (runs)", fontsize=7, color=INK)
        handles = [
            Line2D([], [], color=colour, marker="o", markersize=4.5, linewidth=1.2, label=name)
            for name, colour in (
                ("old model, never updated", COLOURS["old"]),
                ("fresh model, last 3 seasons", COLOURS["fresh"]),
            )
        ]
        figure.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False)
        figure.savefig(path, metadata={"CreationDate": None})
        plt.close(figure)
    return path


def _draw_errors(axes: Axes, seasons: pd.DataFrame) -> None:
    x = seasons["season"].astype(int)
    for kind, colour in COLOURS.items():
        axes.plot(
            x,
            seasons[f"{kind}_error"],
            color=colour,
            linewidth=1.5,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=f"{kind} model",
        )
    axes.set_xticks(x)


def _draw_directions(axes: Axes, seasons: pd.DataFrame) -> None:
    x = seasons["season"].astype(int)
    axes.axhline(0, color=QUIET, linewidth=0.8)
    for kind, colour in COLOURS.items():
        middle = seasons[f"{kind}_direction"]
        low, high = seasons[f"{kind}_direction_low"], seasons[f"{kind}_direction_high"]
        axes.errorbar(
            x + SHIFT[kind],
            middle,
            yerr=[middle - low, high - middle],
            color=colour,
            linestyle="none",
            elinewidth=1.2,
            marker="o",
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )

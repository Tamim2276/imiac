"""The figure of the label effect, for one IEEE column. The style is the same as in `plots.py`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from whyfail.adapters.plots import INK, QUIET, STYLE

# Colour and shape: readers can tell them apart in black and white, too.
LABELS = {
    "famous_wrong": ("famous wrong season", "#257de0", "o", -0.15),
    "quiet_wrong": ("quiet wrong season", "#f47230", "s", 0.15),
}
AGENTS = {
    "normal": "old agent",
    "split": "new agent",
    "blind_first": "answers first",
    "ignore_season": "told to ignore it",
    "one_prompt": "one prompt",
}


def draw_label_effects(effects: pd.DataFrame, path: Path) -> Path:
    """One panel for each LLM, with the same scale. `effects` has one group of cases only."""
    shown = effects[effects["label"].isin(LABELS) & effects["agent"].isin(AGENTS)]
    llms = sorted(shown["llm"].unique())
    furthest = shown[["effect", "low", "high"]].abs().max().max()
    path.parent.mkdir(parents=True, exist_ok=True)
    style = {**STYLE, "axes.grid.axis": "x", "axes.spines.left": False}
    with plt.rc_context(style):
        figure, panels = plt.subplots(
            len(llms),
            sharex=True,
            squeeze=False,
            figsize=(3.5, 0.75 + 1.25 * len(llms)),
            layout="constrained",
        )
        for axes, llm in zip(panels[:, 0], llms, strict=True):
            _draw_one_llm(axes, shown[shown["llm"] == llm])
            axes.set_title(llm, loc="left")
            axes.set_xlim(-furthest - 3, furthest + 3)
        panels[-1, 0].set_xlabel("label effect in percentage points (above 0 = harm)")
        handles = [
            Line2D([], [], color=colour, marker=marker, markersize=4.5, linewidth=1.2, label=name)
            for name, colour, marker, _ in LABELS.values()
        ]
        figure.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False)
        # Without the date in the file, the same numbers always give the same bytes.
        figure.savefig(path, metadata={"CreationDate": None})
        plt.close(figure)
    return path


def _draw_one_llm(axes: Axes, effects: pd.DataFrame) -> None:
    agents = [agent for agent in AGENTS if agent in set(effects["agent"])]
    axes.axvline(0, color=QUIET, linewidth=0.8)
    for label, (_, colour, marker, shift) in LABELS.items():
        own = effects[effects["label"] == label]
        places = [agents.index(agent) + shift for agent in own["agent"]]
        # With too few half-seasons there is no interval. Then only the point is drawn.
        axes.errorbar(
            own["effect"],
            places,
            xerr=[
                (own["effect"] - own["low"]).fillna(0),
                (own["high"] - own["effect"]).fillna(0),
            ],
            color=colour,
            linestyle="none",
            elinewidth=1.2,
            marker=marker,
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
    axes.set_yticks(range(len(agents)), [AGENTS[agent] for agent in agents], color=INK)
    axes.set_ylim(len(agents) - 0.5, -0.5)  # the first agent is at the top

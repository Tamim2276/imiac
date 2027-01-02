"""The figure of the label effect, for one IEEE column. The style is the same as in `plots.py`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    "normal": "free agent",
    "split": "guided agent",
    "blind_first": "answers first",
    "ignore_season": "told to ignore it",
    "one_prompt": "one prompt",
}
# The marks of the two LLMs: the local one, and the strong one for comparison.
LINE = "#c9c8c2"
LLM_MARKS = (
    {"color": "#0b7a5c", "marker": "o", "markersize": 5.5},
    {"color": "#6b6a65", "marker": "s", "markersize": 5.5, "markerfacecolor": "white"},
)


def draw_label_effects(
    effects: pd.DataFrame, path: Path, agents: Mapping[str, str] = AGENTS
) -> Path:
    """One panel for each LLM, with the same scale. `effects` has one group of cases only.

    `agents` has their names and their order.
    """
    shown = effects[effects["label"].isin(LABELS) & effects["agent"].isin(agents)]
    llms = list(shown["llm"].unique())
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
            _draw_one_llm(axes, shown[shown["llm"] == llm], agents)
            axes.set_title(llm, loc="left")
            axes.set_xlim(-furthest - 3, furthest + 3)
        panels[-1, 0].set_xlabel(
            "right causes lost by a wrong season (points)\n"
            "\u2190 fewer mistakes      0 = no effect      more mistakes \u2192"
        )
        handles = [
            Line2D([], [], color=colour, marker=marker, markersize=4.5, linewidth=1.2, label=name)
            for name, colour, marker, _ in LABELS.values()
        ]
        figure.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False)
        # Without the date in the file, the same numbers always give the same bytes.
        figure.savefig(path, metadata={"CreationDate": None})
        plt.close(figure)
    return path


def _draw_one_llm(axes: Axes, effects: pd.DataFrame, names: Mapping[str, str]) -> None:
    agents = [agent for agent in names if agent in set(effects["agent"])]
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
    axes.set_yticks(range(len(agents)), [names[agent] for agent in agents], color=INK)
    axes.set_ylim(len(agents) - 0.5, -0.5)  # the first agent is at the top


def draw_right_causes(shares: pd.DataFrame, path: Path, agents: Sequence[str]) -> Path:
    """The share of right causes: one panel for each test, one row for each agent.

    The line between the two LLMs shows how far the small one is behind. `shares` has the local LLM
    first.
    """
    tests, llms = list(shares["test"].unique()), list(shares["llm"].unique())
    path.parent.mkdir(parents=True, exist_ok=True)
    style = {**STYLE, "axes.grid.axis": "x", "axes.spines.left": False}
    with plt.rc_context(style):
        figure, panels = plt.subplots(
            ncols=len(tests), sharey=True, squeeze=False, figsize=(3.5, 1.75), layout="constrained"
        )
        for axes, test in zip(panels[0], tests, strict=True):
            own = shares[shares["test"] == test]
            table = own.pivot(index="agent", columns="llm", values="right_percent").loc[agents]
            rows = range(len(agents))
            axes.hlines(rows, table.min(axis=1), table.max(axis=1), color=LINE, linewidth=1.2)
            # The local LLM is drawn last, so that its mark is always complete.
            for llm, look in reversed(list(zip(llms, LLM_MARKS, strict=True))):
                axes.plot(table[llm], rows, linestyle="none", label=llm, clip_on=False, **look)
            axes.set_title(test, loc="left")
            axes.set_xlim(0, 100)
            axes.set_xticks([0, 50, 100])
        panels[0, 0].set_yticks(range(len(agents)), agents, color=INK)
        panels[0, 0].set_ylim(len(agents) - 0.5, -0.5)  # the first agent is at the top
        figure.supxlabel("cases where the agent found the true cause (%)", fontsize=7, color=INK)
        handles, names = panels[0, 0].get_legend_handles_labels()
        legend = {"ncols": 2, "frameon": False, "handletextpad": 0.1, "columnspacing": 1.2}
        figure.legend(handles[::-1], names[::-1], loc="outside upper left", **legend)
        figure.savefig(path, metadata={"CreationDate": None})
        plt.close(figure)
    return path

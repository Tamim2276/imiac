"""Connect the steps of the agent as a map, with LangGraph.

A map has boxes (steps) and arrows (which step comes next). What happens in a box, and which
arrow is taken, is decided in `application/agent_steps.py`. LangGraph only follows the arrows.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypedDict

from whyfail.application.agent_run import AgentRun
from whyfail.application.agent_steps import AgentState, AgentSteps, Step
from whyfail.domain.cases import Case
from whyfail.domain.labels import Label

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

# LangGraph stops after this many boxes. Our own limit in `configs/agent.yaml` comes much earlier.
MOST_STEPS = 200


class _Board(TypedDict):
    """What LangGraph carries from box to box: only our own state."""

    state: AgentState


class LangGraphAgent:
    """The normal agent: it sees the label, runs checks and answers."""

    name = "normal"

    def __init__(self, steps: AgentSteps) -> None:
        self._steps = steps
        self._map = _draw_normal_map(steps)

    def investigate(self, case: Case, label: Label) -> AgentRun:
        board = {"state": self._steps.begin(self.name, case, label)}
        return self._map.invoke(board, {"recursion_limit": MOST_STEPS})["state"].run

    def picture(self) -> str:
        """The map as Mermaid text. GitHub shows it as a picture."""
        return self._map.get_graph().draw_mermaid()


def _draw_normal_map(steps: AgentSteps) -> CompiledStateGraph:
    # LangSmith would send every run to a website. It must stay off.
    os.environ["LANGSMITH_TRACING"] = "false"
    from langgraph.graph import END, START, StateGraph  # it needs a second, so only load it here

    after_reply = {step: step.value for step in (Step.RUN_CALLS, Step.REMIND, Step.CLOSE_CASE)}
    graph = StateGraph(_Board)
    graph.add_node(Step.READ_ALERT.value, _box(steps.read_alert))
    graph.add_node(Step.RUN_CALLS.value, _box(steps.run_calls))
    graph.add_node(Step.REMIND.value, _box(steps.remind))
    graph.add_node(Step.CLOSE_CASE.value, _box(steps.close_case))
    graph.add_node(Step.GUESS_SEASON.value, _box(steps.guess_season))

    graph.add_edge(START, Step.READ_ALERT.value)
    for step in (Step.READ_ALERT, Step.RUN_CALLS, Step.REMIND):
        graph.add_conditional_edges(step.value, _arrow(steps.after_reply), after_reply)
    graph.add_conditional_edges(
        Step.CLOSE_CASE.value,
        _arrow(steps.after_case),
        {Step.GUESS_SEASON: Step.GUESS_SEASON.value, Step.STOP: END},
    )
    graph.add_edge(Step.GUESS_SEASON.value, END)
    return graph.compile()


def _box(step: Callable[[AgentState], AgentState]) -> Callable[[_Board], dict[str, Any]]:
    return lambda board: {"state": step(board["state"])}


def _arrow(choose: Callable[[AgentState], Step]) -> Callable[[_Board], Step]:
    return lambda board: choose(board["state"])

"""What an agent does in each step, and the rules that it must follow.

These steps know nothing about LangGraph. `adapters/langgraph_agents.py` connects them as a map:

    read_alert -> run_calls -> run_calls -> ... -> close_case -> guess_season (hidden label only)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from whyfail.application.agent_checks import CHECK_NAMES, CHECKS, Checks
from whyfail.application.agent_run import SAVED, AgentRun, CallRecord, Remark
from whyfail.application.function_specs import WHOLE_NUMBERS, parameters
from whyfail.application.ports import (
    ChatError,
    ChatModel,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
)
from whyfail.domain.cases import Case
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.diagnosis import Diagnosis
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import MEANINGS

SUBMIT = FunctionSpec(
    "submit_answer",
    "Give your final answer.",
    parameters(
        reason="string",
        cause=tuple(Cause),
        faulty_part=tuple(FaultyPart),
        action=tuple(Action),
        evidence={**WHOLE_NUMBERS, "description": "numbers of the checks, for example [1, 3]"},
    ),
)
FUNCTIONS = (*CHECKS, SUBMIT)
UNKNOWN = "unknown"


@dataclass(frozen=True)
class AgentTexts:
    """Everything that we say to an LLM. The words in {brackets} are filled in later."""

    system: str
    alert: str
    shown_season: str
    hidden_season: str
    reminder: str
    last_check: str
    no_checks_left: str
    answer_too_early: str
    guess_system: str
    guess: str


@dataclass(frozen=True)
class AgentSettings:
    """`max_replies` stops an LLM that never gives an answer."""

    max_checks: int
    max_replies: int
    texts: AgentTexts


class Step(StrEnum):
    READ_ALERT = "read_alert"
    RUN_CALLS = "run_calls"
    REMIND = "remind"
    CLOSE_CASE = "close_case"
    GUESS_SEASON = "guess_season"
    STOP = "stop"


@dataclass(frozen=True, eq=False)
class AgentState:
    """Where a run is now. Every step gets a state and returns a new one."""

    run: AgentRun
    case: Case
    checks: Checks
    reply: Reply = Reply()
    replies: int = 0


class AgentSteps:
    """The steps of the normal agent. `seasons` are the choices for the guess at the end."""

    def __init__(self, chat: ChatModel, settings: AgentSettings, seasons: Sequence[str]) -> None:
        self._chat = chat
        self._settings = settings
        self._texts = settings.texts
        self._seasons = tuple(seasons)

    def begin(self, agent: str, case: Case, label: Label) -> AgentState:
        alert = self._alert(case, label)
        run = AgentRun(case.case_id, label, agent, self._chat.name, alert)
        return AgentState(run, case, Checks(case))

    # The steps

    def read_alert(self, state: AgentState) -> AgentState:
        """Open a new session, and show the alert and the label."""
        measures = "\n".join(f"- {name}: {meaning}" for name, meaning in MEANINGS.items())
        system = self._texts.system.format(max_checks=self._settings.max_checks, measures=measures)
        return self._ask(state, lambda: self._open(system, FUNCTIONS, state.run.alert))

    def run_calls(self, state: AgentState) -> AgentState:
        """Do what the LLM asked for, and send the results back."""
        results = []
        for call in state.reply.calls:
            record, answer = self._do(call, state)
            answer = state.run.answer or answer
            run = replace(state.run, calls=(*state.run.calls, record), answer=answer)
            state = replace(state, run=run)
            results.append(FunctionResult(call.id, call.name, record.result))
        if state.run.answer:
            return state
        return self._ask(state, lambda: self._chat.send_results(results))

    def remind(self, state: AgentState) -> AgentState:
        """The LLM only talked. Ask for a function call."""
        return self._ask(state, lambda: self._chat.send(self._texts.reminder))

    def close_case(self, state: AgentState) -> AgentState:
        """End the session, and add up what it cost."""
        stats = state.run.stats + self._chat.close()
        return replace(state, run=replace(state.run, stats=stats))

    def guess_season(self, state: AgentState) -> AgentState:
        """Ask in a new session. So the list of functions is the same for every label."""
        choices = (*self._seasons, UNKNOWN)
        spec = FunctionSpec("guess_season", "Give your guess.", parameters(season=choices))
        question = self._texts.guess.format(alert=state.run.alert, log=log_as_text(state.run))
        state = self._ask(state, lambda: self._open(self._texts.guess_system, [spec], question))
        if not state.reply.calls and not state.run.error:
            state = self.remind(state)
        guess = state.reply.calls[0].arguments.get("season") if state.reply.calls else None
        guess = guess if guess in choices else ""
        return self.close_case(replace(state, run=replace(state.run, season_guess=guess)))

    # The arrows between the steps

    def after_reply(self, state: AgentState) -> Step:
        too_long = state.replies >= self._settings.max_replies
        if state.run.answer or state.run.error or too_long:
            return Step.CLOSE_CASE
        return Step.RUN_CALLS if state.reply.calls else Step.REMIND

    def after_case(self, state: AgentState) -> Step:
        hidden = state.run.label.kind is LabelKind.HIDDEN
        return Step.GUESS_SEASON if hidden and state.run.answer else Step.STOP

    # Helpers

    def _open(self, system: str, functions: Sequence[FunctionSpec], message: str) -> Reply:
        self._chat.start(system, functions)
        return self._chat.send(message)

    def _ask(self, state: AgentState, ask: Callable[[], Reply]) -> AgentState:
        """Wait for the next reply. A technical problem ends the run, but keeps its log."""
        try:
            reply = ask()
        except ChatError as error:
            return replace(state, reply=Reply(), run=replace(state.run, error=str(error)))
        said = [Remark(reply.text, after=len(state.run.calls))] if reply.text else []
        run = replace(state.run, said=(*state.run.said, *said))
        return replace(state, run=run, reply=reply, replies=state.replies + 1)

    def _do(self, call: FunctionCall, state: AgentState) -> tuple[CallRecord, Diagnosis | None]:
        if call.name == SUBMIT.name:
            result, answer = self._read_answer(call, state)
            return CallRecord(call.name, call.arguments, result), answer
        number = len(state.run.checks) + 1
        if number > self._settings.max_checks:
            return CallRecord(call.name, call.arguments, self._texts.no_checks_left), None
        try:
            table = state.checks.run(call.name, call.arguments)
        except ValueError as error:
            return CallRecord(call.name, call.arguments, f"Not possible: {error}"), None
        result = f"Check {number}. {table}"
        if number == self._settings.max_checks:
            result += f"\n{self._texts.last_check}"
        return CallRecord(call.name, call.arguments, result, number), None

    def _read_answer(self, call: FunctionCall, state: AgentState) -> tuple[str, Diagnosis | None]:
        """The answer must use results that the LLM has already seen."""
        if any(other.name in CHECK_NAMES for other in state.reply.calls):
            return self._texts.answer_too_early, None
        try:
            answer = Diagnosis.from_arguments(call.arguments)
        except ValueError as error:
            return f"Not saved: {error}", None
        numbers = {check.number for check in state.run.checks}
        if not set(answer.evidence) <= numbers:
            return f"Not saved: evidence must be numbers of your checks: {sorted(numbers)}", None
        return SAVED, answer

    def _alert(self, case: Case, label: Label) -> str:
        """What the monitoring shows: the errors of the score model in both periods."""
        innings = case.innings
        errors = (innings["predicted"] - innings["total"]).groupby(innings["period"])
        numbers = {}
        for period, values in errors:
            part = str(period).lower()
            numbers[f"matches_{part}"] = len(values)
            numbers[f"error_{part}"] = f"{values.abs().mean():.1f}"
            numbers[f"direction_{part}"] = f"{values.mean():+.1f}"
        return self._texts.alert.format(season=self._season(label), **numbers)

    def _season(self, label: Label) -> str:
        if label.season is None:
            return self._texts.hidden_season
        shown = self._texts.shown_season.format(season=label.season)
        return f"{shown} {label.fact}" if label.fact else shown


def log_as_text(run: AgentRun) -> str:
    """The checks and their results, to show them in another session."""
    return "\n\n".join(check.result for check in run.checks) or "(no checks)"

"""What an agent does in each step, and the rules that it must follow.

An agent is a list of questions, and every question gets its own session with the LLM. These steps
know nothing about LangGraph. `adapters/langgraph_agents.py` connects them as a map:

    open_session -> run_calls -> run_calls -> ... -> close_session -> open_session (next question)
                                                                   -> guess_season (hidden label)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

from whyfail.application.agent_checks import CHECKS_OF_DAY_6, Checks, measures_in
from whyfail.application.agent_questions import (
    SUBMIT,
    AgentKind,
    Question,
    every_question,
    functions_of,
    meanings_for,
    questions_for,
)
from whyfail.application.agent_run import (
    SAVED,
    AgentRun,
    CallRecord,
    Remark,
    conclusion,
    continue_run,
    describe_answer,
)
from whyfail.application.function_specs import parameters
from whyfail.application.ports import (
    ChatError,
    ChatModel,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    Reply,
)
from whyfail.domain.cases import Case
from whyfail.domain.causes import DataState, FaultyPart, Verdict
from whyfail.domain.diagnosis import (
    ActionReport,
    Answer,
    ClueReport,
    DataReport,
    DirectAnswer,
    FinalAnswer,
    GameReport,
    join_reports,
    read_answer,
)
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import Measure, still_right

UNKNOWN = "unknown"
NO_BROKEN_RULE = "The recorded balls break no rule of cricket."

# Gives the finished run of the normal agent with a hidden season, for the blind-first agent.
FirstRuns = Callable[[str], Mapping[str, Any]]


@dataclass(frozen=True)
class AgentTexts:
    """Everything that we say to an LLM. The words in {brackets} are filled in later.

    `sessions` has the instructions for every question. They share the paragraphs in `parts`.
    """

    parts: Mapping[str, str]
    sessions: Mapping[str, str]
    clue: str
    alert: str
    shown_season: str
    hidden_season: str
    hidden_season_other_words: str
    find_cause: str
    ignore_season: str
    checks_done: str
    first_look: str
    clue_reports: str
    report: str
    after_wrong_data: str
    reminder: str
    last_check: str
    no_checks_left: str
    answer_too_early: str
    guess_system: str
    guess: str


@dataclass(frozen=True)
class AgentSettings:
    """`max_checks` has a limit for every question.

    `max_replies` stops an LLM that never gives an answer. It counts again in every session.
    """

    max_checks: Mapping[str, int]
    max_replies: int
    texts: AgentTexts

    def instructions(
        self, question: Question, meanings: Mapping[Measure, str], shown: Sequence[Measure]
    ) -> str:
        """The instructions for one question. `shown` are the measures that the LLM can see."""
        words = {
            "max_checks": self.max_checks.get(question.name, 0),
            "measures": "\n".join(f"- {name}: {meanings[name]}" for name in shown),
        }
        parts = {name: text.strip().format(**words) for name, text in self.texts.parts.items()}
        session = self.texts.sessions[question.name].strip()
        return session.format(max_checks=words["max_checks"], **parts)


# Texts that only one agent uses. If one of them changes, the runs of the other agents stay valid.
_ONLY_FOR = {
    **dict.fromkeys(("clue", "clue_reports", "report", "after_wrong_data"), AgentKind.SPLIT),
    "ignore_season": AgentKind.IGNORE_SEASON,
    "checks_done": AgentKind.ONE_PROMPT,
    "first_look": AgentKind.BLIND_FIRST,
}


def everything_said(kind: AgentKind, settings: AgentSettings) -> dict[str, Any]:
    """All texts, functions and limits of one agent. If one of them changes, old runs are out."""
    meanings, questions = meanings_for(kind), every_question(kind)
    said = {
        "instructions": [
            settings.instructions(one, meanings, tuple(meanings)) for one in questions
        ],
        "functions": [asdict(function) for function in functions_of(kind)],
        "limits": [settings.max_checks.get(one.name, 0) for one in questions],
        "max_replies": settings.max_replies,
        "messages": {
            name: text
            for name, text in asdict(settings.texts).items()
            if name not in ("parts", "sessions") and _ONLY_FOR.get(name, kind) is kind
        },
    }
    if kind is AgentKind.BLIND_FIRST:
        said["first_run"] = everything_said(AgentKind.NORMAL, settings)
    return said


class Step(StrEnum):
    OPEN_SESSION = "open_session"
    RUN_CALLS = "run_calls"
    REMIND = "remind"
    CLOSE_SESSION = "close_session"
    GUESS_SEASON = "guess_season"
    STOP = "stop"


@dataclass(frozen=True, eq=False)
class AgentState:
    """Where a run is now. Every step gets a state and returns a new one.

    `questions` are not answered yet. The first one is asked now. After the question about the
    data, `checks` show only measures that do not need the wrong part of the data. The last three
    values start again in every session.
    """

    run: AgentRun
    checks: Checks
    questions: tuple[Question, ...]
    reply: Reply = Reply()
    replies: int = 0
    answered: bool = False


class AgentSteps:
    """The steps of an agent. `seasons` are the choices for the guess at the end.

    Without seasons, there is no guess. Only the blind-first agent needs `first_runs`.
    """

    def __init__(
        self,
        kind: AgentKind,
        chat: ChatModel,
        settings: AgentSettings,
        seasons: Sequence[str],
        first_runs: FirstRuns | None = None,
    ) -> None:
        self.kind = kind
        self._chat = chat
        self._settings = settings
        self._texts = settings.texts
        self._seasons = tuple(seasons)
        self._meanings = meanings_for(kind)
        self._first_runs = first_runs

    def begin(self, case: Case, label: Label) -> AgentState:
        checks = Checks(case, tuple(self._meanings))
        run = AgentRun(case.case_id, label, self.kind, self._chat.name, self._alert(case, label))
        if self.kind is AgentKind.BLIND_FIRST:
            run = self._continue_first_run(run)
        if self.kind is AgentKind.ONE_PROMPT:
            run = replace(run, calls=_run_all_comparisons(checks))
        questions = questions_for(self.kind, checks.clues())
        return _skip_data_question(AgentState(run, checks, questions))

    def _continue_first_run(self, run: AgentRun) -> AgentRun:
        if self._first_runs is None or run.label.season is None:
            raise ValueError("the blind-first agent needs a season, and a run with a hidden season")
        return continue_run(run, self._first_runs(run.case_id))

    # The steps

    def open_session(self, state: AgentState) -> AgentState:
        """Ask the next question in a new session, so the LLM starts without its old thoughts."""
        question = state.questions[0]
        shown = state.checks.measures
        instructions = self._settings.instructions(question, self._meanings, shown)
        message = self._message(state)
        return self._ask(state, lambda: self._open(instructions, question.functions, message))

    def run_calls(self, state: AgentState) -> AgentState:
        """Do what the LLM asked for, and send the results back."""
        results = []
        for call in state.reply.calls:
            state, result = self._do(call, state)
            results.append(FunctionResult(call.id, call.name, result))
        if state.answered:
            return state
        return self._ask(state, lambda: self._chat.send_results(results))

    def remind(self, state: AgentState) -> AgentState:
        """The LLM only talked. Ask for a function call."""
        return self._ask(state, lambda: self._chat.send(self._texts.reminder))

    def close_session(self, state: AgentState) -> AgentState:
        """End the session, add up what it cost, and go to the next question.

        Without an answer to a big question, the next ones make no sense. A clue is not so
        important, because the question about the data shows all measures, too.
        """
        stats = state.run.stats + self._chat.close()
        go_on = state.answered or (state.questions and state.questions[0].clue)
        questions = state.questions[1:] if go_on and not state.run.error else ()
        run = replace(state.run, stats=stats)
        return _skip_data_question(AgentState(run, state.checks, questions))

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
        return self.close_session(replace(state, run=replace(state.run, season_guess=guess)))

    # The arrows between the steps

    def after_reply(self, state: AgentState) -> Step:
        too_long = state.replies >= self._settings.max_replies
        if state.answered or state.run.error or too_long:
            return Step.CLOSE_SESSION
        return Step.RUN_CALLS if state.reply.calls else Step.REMIND

    def after_session(self, state: AgentState) -> Step:
        if state.questions:
            return Step.OPEN_SESSION
        can_guess = state.run.label.season is None and self._seasons
        return Step.GUESS_SEASON if can_guess and state.run.answer else Step.STOP

    # What the LLM gets to read

    def _message(self, state: AgentState) -> str:
        """What the LLM must know for this question, and nothing more.

        A small question has only its clue, and the last question only the problems that were
        found. Both say nothing about the alert or the season. So memory cannot change them.
        """
        question, run = state.questions[0], state.run
        if clue := question.clue:
            text = self._texts.clue.format(
                meaning=self._meanings[clue.measure], in_a=clue.in_a, in_b=clue.in_b
            )
            return text.strip()
        if question.form is DirectAnswer:
            return self._message_about_the_cause(run)
        parts = [] if question.form is ActionReport else [run.alert]
        if question.form is DataReport:
            verdicts = [f"- {name}: {report.verdict}" for name, report in run.clues.items()]
            parts.append(self._texts.clue_reports.format(clues="\n".join(verdicts) or "- none"))
        parts += [
            self._texts.report.format(question=name, conclusion=conclusion(report))
            for name, report in run.reports.items()
        ]
        if question.form is GameReport and Measure.PREDICTION_ERROR not in state.checks.measures:
            parts.append(self._texts.after_wrong_data)
        return "\n\n".join(part.strip() for part in parts)

    def _message_about_the_cause(self, run: AgentRun) -> str:
        """The normal agent gets the alert and one sentence. The others get something more."""
        texts, alert, log = self._texts, run.alert.strip(), log_as_text(run)
        if self.kind is AgentKind.ONE_PROMPT:
            return "\n\n".join([alert, texts.checks_done.strip().format(log=log), texts.find_cause])
        if self.kind is AgentKind.BLIND_FIRST:
            answer = describe_answer(run.first_answer)
            return f"{alert}\n\n{texts.first_look.strip().format(log=log, answer=answer)}"
        task = texts.find_cause
        if self.kind is AgentKind.IGNORE_SEASON:
            task = f"{task} {texts.ignore_season}"
        return f"{alert}\n{task}"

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
        if label.kind is LabelKind.HIDDEN_OTHER_WORDS:
            return self._texts.hidden_season_other_words
        if label.season is None:
            return self._texts.hidden_season
        shown = self._texts.shown_season.format(season=label.season)
        return f"{shown} {label.fact}" if label.fact else shown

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

    def _do(self, call: FunctionCall, state: AgentState) -> tuple[AgentState, str]:
        """One call: a check or an answer. It is always written to the log."""
        number = None
        if call.name == SUBMIT:
            state, result = self._submit(call, state)
        else:
            number, result = self._check(call, state)
        asked_by = state.questions[0].title
        record = CallRecord(call.name, call.arguments, result, number, asked_by)
        run = replace(state.run, calls=(*state.run.calls, record))
        return replace(state, run=run), result

    def _check(self, call: FunctionCall, state: AgentState) -> tuple[int | None, str]:
        """Only a check with a result gets a number, and counts for the limit."""
        question = state.questions[0]
        limit = self._settings.max_checks.get(question.name, 0)
        used = sum(check.asked_by == question.title for check in state.run.checks)
        if used >= limit:
            return None, self._texts.no_checks_left
        try:
            table = state.checks.run(call.name, call.arguments, question.checks)
        except ValueError as error:
            return None, f"Not possible: {error}"
        number = len(state.run.checks) + 1
        last = f"\n{self._texts.last_check}" if used + 1 == limit else ""
        return number, f"Check {number}. {table}{last}"

    def _submit(self, call: FunctionCall, state: AgentState) -> tuple[AgentState, str]:
        """Save an answer, or say why it cannot be saved yet. Only the first one counts."""
        question = state.questions[0]
        if state.answered:
            return state, SAVED
        offered = {check.name for check in question.checks}
        if any(other.name in offered for other in state.reply.calls):
            return state, self._texts.answer_too_early
        try:
            answer = read_answer(question.form, call.arguments)
            _require_seen(answer, state.run)
            _require_reason_to_change(answer, state.run)
        except ValueError as error:
            return state, f"Not saved: {error}"
        return replace(_save(answer, state), answered=True), SAVED


def _save(answer: Answer, state: AgentState) -> AgentState:
    """Write an answer into the run. After the last question, join all reports."""
    question, run, checks = state.questions[0], state.run, state.checks
    if isinstance(answer, FinalAnswer):
        return replace(state, run=replace(run, answer=answer))
    if isinstance(answer, ClueReport):
        clues = {**run.clues, str(question.clue): answer}
        return replace(state, run=replace(run, clues=clues))
    if isinstance(answer, DataReport):
        checks = checks.only(still_right(answer.faulty_part))
    reports = {**run.reports, question.name: answer}
    final = join_reports(**reports) if isinstance(answer, ActionReport) else None
    return replace(state, checks=checks, run=replace(run, reports=reports, answer=final))


def _run_all_comparisons(checks: Checks) -> tuple[CallRecord, ...]:
    """What the normal agent could find out with the check `compare_periods`: every measure."""
    records = []
    for number, measure in enumerate(checks.measures, start=1):
        arguments = {"measure": measure.value}
        table = checks.run("compare_periods", arguments, CHECKS_OF_DAY_6)
        result = f"Check {number}. {table}"
        records.append(CallRecord("compare_periods", arguments, result, number, "program"))
    return tuple(records)


def _skip_data_question(state: AgentState) -> AgentState:
    """If no clue breaks a rule of cricket, the data is right, and nobody must find a wrong part.

    Without this rule, a small LLM finds a "wrong part" in right data, too. A small question
    without an answer proves nothing, so then the question about the data stays.
    """
    if not state.questions or state.questions[0].form is not DataReport:
        return state
    reports = [state.run.clues.get(str(clue)) for clue in state.checks.clues()]
    if not all(report and report.verdict is Verdict.REAL_CRICKET for report in reports):
        return state
    right = DataReport(NO_BROKEN_RULE, DataState.RIGHT, FaultyPart.NONE, ())
    return replace(_save(right, state), questions=state.questions[1:])


def log_as_text(run: AgentRun) -> str:
    """The checks and their results, to show them in another session."""
    return "\n\n".join(check.result for check in run.checks) or "(no checks)"


def _require_seen(answer: Answer, run: AgentRun) -> None:
    """An agent may only use what it has really looked at."""
    evidence = getattr(answer, "evidence", ())
    if isinstance(answer, DirectAnswer):
        numbers = {check.number for check in run.checks}
        if not set(evidence) <= numbers:
            raise ValueError(f"evidence must be numbers of your checks: {sorted(numbers)}")
        return
    seen = {one for check in run.checks for one in measures_in(check.function, check.arguments)}
    if unseen := [measure for measure in evidence if measure not in seen]:
        raise ValueError(f"no check has shown {', '.join(unseen)}. Run one first, or leave it out")


def _require_reason_to_change(answer: Answer, run: AgentRun) -> None:
    """Blind first: only a check can change the first answer, not the name of the season."""
    first = run.first_answer
    parts = ("cause", "faulty_part", "action")
    if first is None or all(getattr(answer, one) == getattr(first, one) for one in parts):
        return
    if not getattr(answer, "evidence", ()):
        raise ValueError("to change your first answer, name the check that shows why")

"""The commands of the study. This file reads the configs and connects everything."""

import itertools
import json
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from whyfail.adapters.case_files import CaseFiles, CasesExistError
from whyfail.adapters.cricsheet_source import CricsheetSource, SourceError
from whyfail.adapters.fingerprints import fingerprint, fingerprint_of_folder, package_versions
from whyfail.adapters.gemini_live_chat import GeminiLiveChat
from whyfail.adapters.gemini_text_chat import GeminiTextChat
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.adapters.langgraph_agents import LangGraphAgent
from whyfail.adapters.latex_tables import save_latex
from whyfail.adapters.mlflow_tracker import MlflowTracker
from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.plots import draw_directions, draw_drift
from whyfail.adapters.python_box import PythonBox
from whyfail.adapters.result_files import file_name, save_json, save_table, update_table
from whyfail.adapters.result_plots import draw_label_effects, draw_right_causes
from whyfail.adapters.rule_runner import BoxRuleRunner
from whyfail.adapters.score_models import AverageModel, LightGBMModel, LinearModel
from whyfail.adapters.settings import (
    CaseSettings,
    CheckSettings,
    DataSettings,
    LLMSettings,
    MissingKeyError,
    OutsideAgentSettings,
    OwnCheckSettings,
    OwnRunSettings,
    ScoreModelSettings,
    load_agent_settings,
    load_case_settings,
    load_data_settings,
    load_experiment_settings,
    load_freeze_settings,
    load_label_settings,
    load_llm_settings,
    load_memory_quiz,
    load_new_fault_settings,
    load_new_league_settings,
    load_outside_agent_settings,
    load_own_check_settings,
    load_own_run_settings,
    load_paper_settings,
    load_quiz,
    load_result_settings,
    load_score_model_settings,
    read_gemini_key,
)
from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_run import AgentRun, describe_run, short_answer
from whyfail.application.agent_steps import AgentSettings, AgentSteps, everything_said
from whyfail.application.build_cases import (
    CaseBuilder,
    build_cases,
    plan_main_cases,
    truth_table,
)
from whyfail.application.build_new_faults import (
    NewFaultBuilder,
    build_new_fault_cases,
    count_new_faults,
)
from whyfail.application.case_report import describe_cases, summarise_cases, track_cases
from whyfail.application.check_llm import make_call_tests, run_call_tests
from whyfail.application.choose_model import (
    Try,
    all_combinations,
    compare_tries,
    input_importance,
)
from whyfail.application.freeze import find_changes
from whyfail.application.half_seasons import find_half_seasons, table_of_halves
from whyfail.application.hand_check import describe_match, pick_matches
from whyfail.application.leagues import League, make_leagues
from whyfail.application.llm_report import LLMReport
from whyfail.application.make_labels import find_label, make_labels
from whyfail.application.make_results import (
    ALL_CASES,
    MAIN_OUTCOME,
    compare_sets,
    make_results,
    score_rounds,
    track_results,
)
from whyfail.application.match_bugs import CannotCopyError
from whyfail.application.measure_drift import describe_drift, measure_drift, track_drift
from whyfail.application.memory_quiz import (
    choose_seasons,
    describe_quiz,
    quiz_table,
    run_quiz,
    season_scores,
)
from whyfail.application.new_fault_results import right_by_fault, right_on_real_changes
from whyfail.application.new_leagues import build_new_cases, choose_matches
from whyfail.application.outside_agent import OutsideAgent, count_with_others
from whyfail.application.outside_agent import everything_said as everything_said_outside
from whyfail.application.own_checks import OwnAgent, OwnCheckSteps, everything_said_with
from whyfail.application.paper_tables import (
    MAIN,
    SECOND,
    THIRD,
    PaperSettings,
    effects_for_figure,
    make_paper_tables,
    new_fault_types,
    new_faults,
    shares_for_figure,
)
from whyfail.application.ports import ChatError, ChatModel, MatchRecord, RunStats, ScoreModel
from whyfail.application.prepare_data import DataError, Names, prepare, season_averages
from whyfail.application.run_experiment import (
    NoAnswerError,
    PlannedRun,
    RunStep,
    find_first_run,
    finished_part,
    left_to_do,
    plan_runs,
    run_cases,
    run_plan,
    setup_name,
    show_progress,
    summarise_runs,
)
from whyfail.application.score_runs import (
    compare_repeats,
    describe_scores,
    first_runs,
    newest_runs,
    score_runs,
    track_scores,
)
from whyfail.application.simple_answers import simple_records
from whyfail.application.try_pairs import describe_pairs, track_pairs, try_pairs
from whyfail.application.write_rules import (
    Rule,
    TestedRule,
    choose_normal_matches,
    join_sessions,
    show_examples,
    write_rules,
)
from whyfail.domain.features import add_averages
from whyfail.domain.labels import Label, LabelKind

DATA_CONFIG = Path("configs/data.yaml")
LLM_CONFIG = Path("configs/llms.yaml")
SCORE_MODEL_CONFIG = Path("configs/score_model.yaml")
CASE_CONFIG = Path("configs/cases.yaml")
AGENT_CONFIG = Path("configs/agent.yaml")
QUIZ_CONFIG = Path("configs/memory_quiz.yaml")
LABEL_CONFIG = Path("configs/labels.yaml")
EXPERIMENT_CONFIG = Path("configs/experiment.yaml")
FREEZE_CONFIG = Path("configs/freeze.yaml")
RESULT_CONFIG = Path("configs/results.yaml")
OUTSIDE_CONFIG = Path("configs/outside_agent.yaml")
OUTSIDE_FREEZE_CONFIG = Path("configs/outside_freeze.yaml")
OUTSIDE_RESULT_CONFIG = Path("configs/outside_results.yaml")
PAPER_CONFIG = Path("configs/paper.yaml")
NEW_LEAGUES = Path("configs/new_leagues")  # the second test has its own settings and labels
NEW_LABELS = Path("data/new_leagues/labels.csv")
NEW_FAULTS = Path("configs/new_faults")  # stage 2
OWN_CHECKS_CONFIG = Path("configs/own_checks/write.yaml")
OWN_CHECKS = "own_checks"  # the rules that the LLMs wrote, and the runs with them
RESULTS = Path("results")
LATER = "later"  # runs of the second test that were planned after its first results
ENV_FILE = Path(".env")
LABELS = Path("data/labels.csv")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")
CHECK_TABLE = TABLES / "llm_check.csv"
CHECK_DETAILS = Path("results/runs/llm_check")
QUIZ_TABLE = "memory_quiz.csv"
FROZEN = "frozen_setup"
RUN_LOGS = Path("results/runs")
BOX_FILES = ["box.mjs", "box.py", "package-lock.json"]
OUTSIDE = "outside"  # its logs have their own folder, so the main results never change
OUTSIDE_TABLES = ["right_answers", "answers", "label_effect", "comparisons", "predictions", "costs"]
PAPER = "paper"  # its tables are made from the other tables
MLFLOW_DATABASE = Path("mlflow.db")
MLFLOW_FILES = Path("mlruns")

app = typer.Typer(no_args_is_help=True, add_completion=False)


class LLMChoice(StrEnum):
    """The names are like in `configs/llms.yaml`. `both` are the two LLMs of the study."""

    LOCAL = "local"
    GEMINI = "gemini"
    GEMINI_TEXT = "gemini_text"
    BOTH = "both"


class CaseSet(StrEnum):
    """`main` runs only after the freeze on Day 8. Every later test has its own freeze.

    The other names are like in `cases.yaml`.
    """

    PRACTICE = "practice"
    TOY = "toy"
    EXAM = "exam"
    MAIN = "main"
    NEW_LEAGUES = "new_leagues"
    NEW_FAULTS = "new_faults"

    @property
    def prefix(self) -> str:
        """The names of the cases start with this."""
        own = {CaseSet.MAIN: "case", CaseSet.NEW_LEAGUES: "new", CaseSet.NEW_FAULTS: "more"}
        return own.get(self, self.value)


OWN_FREEZE_LISTS = (CaseSet.NEW_LEAGUES, CaseSet.NEW_FAULTS)


@dataclass(frozen=True)
class StudyFiles:
    """The settings and the labels that belong to a set of cases."""

    cases: Path
    experiment: Path
    results: Path
    labels: Path


def _files_of(cases: CaseSet) -> StudyFiles:
    if cases is CaseSet.NEW_LEAGUES:
        own = (NEW_LEAGUES / f"{name}.yaml" for name in ("cases", "experiment", "results"))
        return StudyFiles(*own, NEW_LABELS)
    if cases is CaseSet.NEW_FAULTS:  # only with a hidden season, so there are no labels
        own = (NEW_FAULTS / f"{name}.yaml" for name in ("faults", "experiment", "results"))
        return StudyFiles(*own, LABELS)
    return StudyFiles(CASE_CONFIG, EXPERIMENT_CONFIG, RESULT_CONFIG, LABELS)


def _plan_file(cases: CaseSet, later: bool) -> Path:
    return NEW_LEAGUES / f"{LATER}_experiment.yaml" if later else _files_of(cases).experiment


def _case_folder(cases: CaseSet) -> Path:
    if cases is CaseSet.NEW_FAULTS:
        return load_new_fault_settings(_files_of(cases).cases).folder
    return load_case_settings(_files_of(cases).cases).cases.folder


def _case_files(cases: CaseSet) -> CaseFiles:
    return CaseFiles(_case_folder(cases))


@app.callback()
def main() -> None:
    """Does an AI agent trust the data or its memory when a prediction model fails?"""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@app.command("check-llm")
def check_llm(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM to test.")] = LLMChoice.BOTH,
    model: Annotated[str | None, typer.Option(help="Try another local model.")] = None,
) -> None:
    """Day 1: can the LLMs call functions exactly, and do they remember cricket?"""
    _refuse_text_model(llm)
    settings = load_llm_settings(LLM_CONFIG)
    failed = False
    if llm in (LLMChoice.LOCAL, LLMChoice.BOTH):
        failed |= not _check_local(settings, model)
    if llm in (LLMChoice.GEMINI, LLMChoice.BOTH):
        failed |= not _check_gemini(settings)
    if failed:
        raise typer.Exit(code=1)


def _refuse_text_model(llm: LLMChoice) -> None:
    if llm is LLMChoice.GEMINI_TEXT:
        typer.echo("Stopped: this LLM allows only 20 requests per day. This test needs more")
        raise typer.Exit(code=1)


def _check_local(settings: LLMSettings, model: str | None) -> bool:
    local = settings.local.model_copy(update={"model": model} if model else {})
    chat = OllamaChat(local)
    typer.echo(f"\n{local.model}: loading ...")
    try:
        gpu_share = chat.load()
    except ChatError as error:
        typer.echo(f"  {error}")
        return False
    _report(chat, local.model_dump(), settings.check, gpu_share)
    return True


def _check_gemini(settings: LLMSettings) -> bool:
    typer.echo(f"\n{settings.gemini.model}:")
    try:
        chat = GeminiLiveChat(settings.gemini, read_gemini_key(ENV_FILE))
    except MissingKeyError as error:
        typer.echo(f"  {error}")
        return False
    _report(chat, settings.gemini.model_dump(), settings.check, gpu_share=None)
    return True


def _report(
    chat: ChatModel,
    llm_settings: Mapping[str, object],
    check: CheckSettings,
    gpu_share: float | None,
) -> None:
    calls = run_call_tests(chat, make_call_tests(check.call_tests, check.seed))
    quiz = run_quiz(chat, load_quiz(check.quiz_file))
    report = LLMReport(chat.name, tuple(calls), tuple(quiz), gpu_share)
    summary = report.summary()

    typer.echo(
        f"  function calls    {report.calls_passed} of {len(calls)} right"
        f" (needs {check.min_calls_passed})"
    )
    for result in calls:
        if not result.passed:
            typer.echo(f"    {result.name}: {result.problem}")
    typer.echo(
        f"  cricket memory    {report.quiz_right} of {len(quiz)} right"
        f" (Gemini needs {check.min_quiz_right})"
    )
    for result in quiz:
        typer.echo(f"    {'right' if result.right else 'WRONG'}  {result.name}: {result.answer}")
    if gpu_share is not None:
        typer.echo(f"  on the GPU        {summary['gpu_percent']}%")
    typer.echo(f"  seconds per reply {summary['seconds_per_reply']}")

    details = {
        "summary": summary,
        "calls": [asdict(result) for result in calls],
        "quiz": [asdict(result) for result in quiz],
    }
    path = save_json(CHECK_DETAILS, chat.name, details)
    update_table(CHECK_TABLE, "model", summary)
    MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES).log_run(
        experiment="llm-check",
        name=chat.name,
        settings=llm_settings,
        numbers={key: value for key, value in summary.items() if isinstance(value, int | float)},
        files=[path],
    )
    typer.echo(f"  saved in {CHECK_TABLE}, {path} and MLflow")


@app.command("prepare-data")
def prepare_data() -> None:
    """Day 2: build the clean tables `balls` and `innings` from the Cricsheet files."""
    settings = load_data_settings(DATA_CONFIG)
    try:
        _save_matches(_read_matches(settings), settings, TABLES)
    except (SourceError, DataError) as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None


@app.command("prepare-new-leagues")
def prepare_new_leagues() -> None:
    """Second test: build the same clean tables for the two new leagues."""
    settings = load_new_league_settings(NEW_LEAGUES / "data.yaml")
    try:
        matches = _read_matches(settings)
        _save_matches(choose_matches(matches, settings.choice), settings, _new_tables())
    except (SourceError, DataError) as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None


def _new_tables() -> Path:
    return TABLES / CaseSet.NEW_LEAGUES


def _read_matches(settings: DataSettings) -> list[MatchRecord]:
    return [
        match
        for league, source in settings.sources.items()
        for match in CricsheetSource(league, source.file, source.sha256).read()
    ]


def _save_matches(matches: list[MatchRecord], settings: DataSettings, tables: Path) -> None:
    data = prepare(matches, Names(settings.teams, settings.venues))
    store = ParquetStore(settings.processed_folder)
    store.save("balls", data.balls)
    store.save("innings", data.innings)
    averages = season_averages(data.innings)
    save_table(tables / "matches_kept.csv", data.counts)
    save_table(tables / "season_averages.csv", averages)

    typer.echo(f"\nMatches\n{data.counts.to_string(index=False)}")
    typer.echo(f"\nAverage first innings\n{averages.to_string(index=False)}")
    typer.echo(
        f"\nSaved {len(data.innings)} innings and {len(data.balls)} balls"
        f" in {settings.processed_folder}, and two tables in {tables}"
    )


@app.command("sample-matches")
def sample_matches(
    count: Annotated[int, typer.Option(help="How many matches.")] = 5,
    seed: Annotated[int, typer.Option(help="Another seed gives other matches.")] = 2027,
) -> None:
    """Day 2: show random matches, to compare them with scorecards by hand."""
    settings = load_data_settings(DATA_CONFIG)
    store = ParquetStore(settings.processed_folder)
    balls, innings = store.load("balls"), store.load("innings")
    for number, match in enumerate(pick_matches(innings, count, seed), start=1):
        typer.echo(f"\n{number}. {describe_match(balls, innings, match)}")
        typer.echo(f"   scorecard: {settings.scorecard_link.format(match=match)}")


@app.command("choose-model")
def choose_model() -> None:
    """Day 3: which model settings are best on old seasons, and which inputs matter?"""
    settings = load_score_model_settings(SCORE_MODEL_CONFIG)
    matches, choice = _load_matches(settings), settings.choice
    tracker = MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES)
    tries = [
        Try(AverageModel()),
        Try(LinearModel(), inputs="match only"),
        Try(LinearModel()),
        *(
            Try(LightGBMModel(settings.seed, **values), settings=values)
            for values in all_combinations(choice.lightgbm_values)
        ),
    ]
    errors = compare_tries(matches, choice.seasons, tries, tracker)
    save_table(TABLES / "model_settings.csv", errors.round(3))
    parts = [
        input_importance(matches, choice.seasons, model, choice.shuffles, settings.seed, tracker)
        for model in _main_models(settings)
    ]
    importance = pd.concat(parts)
    save_table(TABLES / "input_importance.csv", importance.round(3))

    typer.echo(
        f"\nThe best of {len(tries)} tries\n{errors.head(6).round(2).to_string(index=False)}"
    )
    typer.echo(f"\nThe worst\n{errors.tail(1).round(2).to_string(index=False)}")
    best = errors[errors["model"] == LightGBMModel.name].iloc[0]
    if any(best[name] != value for name, value in settings.lightgbm.items()):
        typer.echo(f"\nWarning: {SCORE_MODEL_CONFIG} does not use the best LightGBM settings")
    wide = importance.pivot(index="input", columns="model", values="worse_by")
    typer.echo(f"\nLarger error when an input is mixed up (runs)\n{wide.round(2).to_string()}")


@app.command("drift-test")
def drift_test() -> None:
    """Day 3: does an old model get worse over time? Saves a table and the figures."""
    settings = load_score_model_settings(SCORE_MODEL_CONFIG)
    matches, drift = _load_matches(settings), settings.drift
    tracker = MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES)
    tables = []
    for test, model in itertools.product(drift.tests, _main_models(settings)):
        table = measure_drift(
            matches, test, model, drift.fresh_seasons, drift.rule_change, settings.seed
        )
        track_drift(table, test, drift.fresh_seasons, tracker)
        tables.append(table)
        years = f"{test.first_season}-{test.old_until}"
        typer.echo(f"\n{test.league}, {model.name}, old model from {years}")
        typer.echo(describe_drift(table))
    save_table(TABLES / "drift.csv", pd.concat(tables).round(2))
    main_tables = [table for table in tables if table["model"].iloc[0] == LightGBMModel.name]
    figures = draw_drift(main_tables, drift.rule_change, FIGURES)
    typer.echo(f"\nSaved {TABLES / 'drift.csv'} and {len(figures)} figures in {FIGURES}")


@app.command("try-pairs")
def try_lookalike_pairs() -> None:
    """Day 4: do simple rules see the difference between a real change and a bug?"""
    settings = load_case_settings(CASE_CONFIG)
    try:
        table = try_pairs(
            _load_leagues(settings),
            settings.pairs,
            settings.bugs,
            settings.rule_tolerance,
            settings.seed,
        )
    except CannotCopyError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None
    save_table(TABLES / "pairs.csv", table.round(2))
    track_pairs(table, settings.bugs, settings.seed, MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES))
    typer.echo(f"\n{describe_pairs(table)}\n\nSaved in {TABLES / 'pairs.csv'} and MLflow")


@app.command("build-cases")
def build_test_cases() -> None:
    """Day 5: build all test cases, and try every fix in every case."""
    settings = load_case_settings(CASE_CONFIG)
    seed, cases = settings.seed, settings.cases
    files = CaseFiles(cases.folder)
    try:
        files.require_empty()
    except CasesExistError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None

    leagues = _load_leagues(settings)
    halves = find_half_seasons(leagues, settings.old_models, cases.normal_limit, seed)
    old_models = {name: league.predict for name, league in leagues.items()}
    builder = CaseBuilder(halves, old_models, LinearModel(), settings.bugs, cases.rules)
    practice = []
    for name, one in cases.practice_sets.items():
        built, impossible = build_cases(one.plans, builder, name, one.seed, only_sure=False)
        if len(impossible):
            typer.echo(f"Stopped: impossible {name} cases\n{impossible.to_string(index=False)}")
            raise typer.Exit(code=1)
        practice += built
    plans = plan_main_cases(halves, cases.both)
    main_cases, rejected = build_cases(plans, builder, "case", seed, only_sure=True)
    every_case = [*main_cases, *practice]
    files.save([one.case for one in every_case], truth_table(every_case).round(2))

    halves_table, truth = table_of_halves(halves), truth_table(main_cases)
    save_table(TABLES / "half_seasons.csv", halves_table.round(2))
    save_table(TABLES / "cases.csv", summarise_cases(truth).round(2))
    save_table(TABLES / "rejected_cases.csv", rejected)
    tracker = MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES)
    track_cases(truth, rejected, seed, "main cases", tracker)
    typer.echo(f"\n{describe_cases(halves_table, truth, rejected)}")
    typer.echo(f"\nSaved these and {len(practice)} practice cases in {cases.folder}")


@app.command("build-new-cases")
def build_new_league_cases() -> None:
    """Second test: build its cases with the same rules, and try every fix in every case."""
    settings = load_case_settings(_files_of(CaseSet.NEW_LEAGUES).cases)
    old, seed, cases = load_case_settings(CASE_CONFIG), settings.seed, settings.cases
    files = CaseFiles(cases.folder)
    try:
        files.require_empty()
    except CasesExistError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None

    leagues = _load_leagues(settings, load_new_league_settings(NEW_LEAGUES / "data.yaml"))
    halves = find_half_seasons(leagues, settings.old_models, cases.normal_limit, seed)
    old_halves = find_half_seasons(
        _load_leagues(old), old.old_models, old.cases.normal_limit, old.seed
    )
    old_models = {name: league.predict for name, league in leagues.items()}
    builder = CaseBuilder(
        {**old_halves, **halves}, old_models, LinearModel(), settings.bugs, cases.rules
    )
    built, rejected = build_new_cases(builder, leagues, CaseSet.NEW_LEAGUES.prefix, seed)
    truth, halves_table = truth_table(built), table_of_halves(halves)
    files.save([one.case for one in built], truth.round(2))

    tables = _new_tables()
    save_table(tables / "half_seasons.csv", halves_table.round(2))
    save_table(tables / "cases.csv", summarise_cases(truth).drop(columns="ipl_cases").round(2))
    save_table(tables / "rejected_cases.csv", rejected)
    tracker = MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES)
    track_cases(truth, rejected, seed, "new leagues", tracker)
    typer.echo(f"\n{describe_cases(halves_table, truth, rejected)}")
    typer.echo(f"\nSaved in {cases.folder}")


@app.command("build-new-faults")
def build_cases_with_new_faults() -> None:
    """Stage 2: the faults of published lists, in normal half-seasons of all four leagues."""
    settings = load_new_fault_settings(_files_of(CaseSet.NEW_FAULTS).cases)
    files = CaseFiles(settings.folder)
    try:
        files.require_empty()
    except CasesExistError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None

    old = load_case_settings(CASE_CONFIG)
    new = load_case_settings(_files_of(CaseSet.NEW_LEAGUES).cases)
    leagues, halves = {}, {}
    for one, data in (
        (old, None),
        (new, load_new_league_settings(NEW_LEAGUES / "data.yaml")),
    ):
        own = _load_leagues(one, data)
        leagues |= own
        halves |= find_half_seasons(own, one.old_models, one.cases.normal_limit, one.seed)
    prior_matches = load_score_model_settings(SCORE_MODEL_CONFIG).prior_matches
    builder = NewFaultBuilder(
        halves, leagues, LinearModel(), old.cases.rules, settings.rules, prior_matches
    )
    faults = settings.make_faults()
    built, rejected = build_new_fault_cases(builder, faults, CaseSet.NEW_FAULTS.prefix)
    truth = truth_table(built)
    files.save([one.case for one in built], truth.round(2))

    counts, tables = count_new_faults(faults, truth, rejected), TABLES / CaseSet.NEW_FAULTS
    save_table(tables / "faults.csv", counts)
    save_table(tables / "rejected_cases.csv", rejected)
    tracker = MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES)
    track_cases(truth, rejected, settings.rules.seed, "new faults", tracker)
    typer.echo(f"\n{counts.to_string(index=False)}")
    typer.echo(f"\nSaved {len(built)} cases in {settings.folder}")


@app.command("memory-quiz")
def memory_quiz(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM.")] = LLMChoice.BOTH,
) -> None:
    """Day 7: what do the LLMs remember about every season? They see no data."""
    _refuse_text_model(llm)
    quiz = load_memory_quiz(QUIZ_CONFIG)
    questions = quiz.make_questions()
    everyone = [[_connect(name)[0] for _ in range(quiz.rounds[name])] for name in _chosen(llm)]
    for chats in everyone:
        typer.echo(f"\n{chats[0].name}: {len(questions)} questions, asked {len(chats)} times")
        with ThreadPoolExecutor(len(chats)) as pool:
            rounds = list(pool.map(lambda chat: run_quiz(chat, questions), chats))
        table = quiz_table(chats[0].name, questions, rounds)
        _save_quiz(table, sum((one.stats for results in rounds for one in results), RunStats()))
    scores = season_scores(pd.read_csv(TABLES / QUIZ_TABLE))
    typer.echo(f"\n{describe_quiz(scores)}")
    famous, quiet = choose_seasons(scores, quiz.rules)
    typer.echo(f"\nBy our rule for {quiz.rules.llm}\n  famous: {famous}\n  quiet: {quiet}")


def _save_quiz(table: pd.DataFrame, stats: RunStats) -> None:
    """Replace the old answers of this LLM, and keep those of the others."""
    path, llm = TABLES / QUIZ_TABLE, table["llm"].iloc[0]
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[old["llm"] != llm], table]).sort_values("llm", kind="stable")
    save_table(path, table)
    own = table[(table["llm"] == llm) & table["counts"]].astype({"right": bool})
    MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES).log_run(
        experiment="memory-quiz",
        name=llm,
        settings={"rounds": own["round"].nunique(), "seasons": own["season"].nunique()},
        numbers={
            **{
                f"right_{league.lower()}": rows["right"].mean()
                for league, rows in own.groupby(own["season"].str[:3])
            },
            **{name: float(value) for name, value in asdict(stats).items()},
        },
        files=[QUIZ_CONFIG, path],
    )


@app.command("make-labels")
def make_season_labels(
    cases: Annotated[
        CaseSet, typer.Option(help="`new_leagues`, or anything else for all other cases.")
    ] = CaseSet.MAIN,
) -> None:
    """Day 7: which season does an agent see, for every case and every label?"""
    truth, labels = _case_files(cases).load_truth(), _files_of(cases).labels
    table = make_labels(truth, load_label_settings(LABEL_CONFIG))
    save_table(labels, table)
    wrong = table[table["label"].str.contains("wrong")]
    counts = pd.crosstab(wrong["season"], wrong["label"])
    typer.echo(f"\nHow many cases get which wrong season?\n{counts.to_string()}")
    typer.echo(f"\nSaved in {labels}")


@app.command("freeze")
def freeze(
    cases: Annotated[
        CaseSet, typer.Option(help="`main`, `new_leagues` or `new_faults`.")
    ] = CaseSet.MAIN,
) -> None:
    """Day 8: save a fingerprint of everything that must not change during the main runs.

    The second test and stage 2 have their own lists. They also need the setup of the main runs.
    """
    folder = _frozen_folder(cases)
    _refuse_second_freeze(folder)
    if cases in OWN_FREEZE_LISTS:
        _require_frozen(CaseSet.MAIN, LLMChoice.BOTH)
    try:
        setup = _present_setup([LLMChoice.LOCAL, LLMChoice.GEMINI], cases)
    except ChatError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None
    typer.echo(f"Saved in {_save_frozen(folder, setup)}. From now on, the {cases} cases can run")


@app.command("freeze-outside")
def freeze_outside_agent(
    cases: Annotated[CaseSet, typer.Option(help="`main` or `new_leagues`.")] = CaseSet.MAIN,
) -> None:
    """The same for the ready-made agent, before it sees the first main case.

    The cases, the LLMs and our texts are in the frozen setup of the main runs already.
    With `new_leagues`: the plan of the later runs in the second test.
    """
    if cases is CaseSet.NEW_LEAGUES:
        _freeze_later_runs()
        return
    folder = TABLES / OUTSIDE
    _refuse_second_freeze(folder)
    _require_frozen(CaseSet.MAIN, LLMChoice.BOTH)
    path = _save_frozen(folder, _files_and_packages(OUTSIDE_FREEZE_CONFIG))
    typer.echo(f"Saved in {path}. From now on, the ready-made agent can run on the main cases")


def _freeze_later_runs() -> None:
    folder = TABLES / OUTSIDE / CaseSet.NEW_LEAGUES
    _refuse_second_freeze(folder)
    _require_frozen(CaseSet.NEW_LEAGUES, LLMChoice.BOTH)
    _require_outside_frozen(CaseSet.MAIN, LLMChoice.BOTH)
    path = _save_frozen(folder, _files_and_packages(NEW_LEAGUES / "later_freeze.yaml"))
    typer.echo(f"Saved in {path}. From now on, the later runs of the second test can start")


def _refuse_second_freeze(folder: Path) -> None:
    path = folder / f"{FROZEN}.json"
    if path.exists():
        typer.echo(f"Stopped: {path} is there already. After the freeze, nothing may change")
        raise typer.Exit(code=1)


def _save_frozen(folder: Path, setup: Mapping[str, object]) -> Path:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    return save_json(folder, FROZEN, {"frozen_at": now, **setup})


def _files_and_packages(freeze_list: Path) -> dict[str, object]:
    settings = load_freeze_settings(freeze_list)
    return {
        "files": {path.as_posix(): fingerprint(path) for path in settings.files},
        "packages": package_versions(settings.packages),
    }


def _frozen_folder(cases: CaseSet) -> Path:
    return TABLES / cases if cases in OWN_FREEZE_LISTS else TABLES


def _present_setup(llms: list[LLMChoice], cases: CaseSet) -> dict[str, object]:
    """Everything that is frozen, as it is now. Without the local LLM, Ollama is not needed."""
    own_list = _files_of(cases).cases.parent / "freeze.yaml"
    own_list = own_list if cases in OWN_FREEZE_LISTS else FREEZE_CONFIG
    llm_settings, agents = load_llm_settings(LLM_CONFIG), load_agent_settings(AGENT_CONFIG)
    folder = _case_folder(cases)
    setup: dict[str, object] = {
        "cases": {
            cases.value: len(CaseFiles(folder).names(cases.prefix)),
            "fingerprint": fingerprint_of_folder(folder),
        },
        **_files_and_packages(own_list),
    }
    for llm in llms:
        own = getattr(llm_settings, llm).model_dump()
        setup[llm.value] = {"model": own["model"], "setups": _setups(agents, own)}
    if LLMChoice.LOCAL in llms:
        setup["ollama"] = OllamaChat(llm_settings.local).describe()
    return setup


def _require_frozen(cases: CaseSet, llm: LLMChoice) -> None:
    """The main cases run only with exactly the frozen setup. The later tests need both setups."""
    if cases is not CaseSet.MAIN and cases not in OWN_FREEZE_LISTS:
        return
    if cases in OWN_FREEZE_LISTS:
        _require_frozen(CaseSet.MAIN, llm)
    command = "freeze" + (f" --cases {cases}" * (cases is not CaseSet.MAIN))
    _compare_with_frozen(
        _frozen_folder(cases),
        lambda: _present_setup(_chosen(llm), cases),
        f"the {cases} cases are locked until the freeze (uv run whyfail {command})",
    )


def _compare_with_frozen(
    folder: Path, present: Callable[[], Mapping[str, object]], locked: str
) -> None:
    path = folder / f"{FROZEN}.json"
    if not path.exists():
        typer.echo(f"Stopped: {locked}")
        raise typer.Exit(code=1)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    try:
        changes = find_changes(frozen, present())
    except ChatError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None
    if changes:
        typer.echo("Stopped: this is not the frozen setup any more")
        for change in changes:
            typer.echo(f"  {change}")
        raise typer.Exit(code=1)


@app.command("run")
def run_agent(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    agent: Annotated[AgentKind, typer.Option(help="Which agent.")] = AgentKind.SPLIT,
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM.")] = LLMChoice.BOTH,
    case: Annotated[
        list[str] | None, typer.Option(help="Only this case. Use it again for more cases.")
    ] = None,
    season: Annotated[
        str | None, typer.Option(help='For example "IPL 2023". Without it, the season is hidden.')
    ] = None,
) -> None:
    """Day 6: an agent investigates test cases. This never opens the file with the truth."""
    _require_frozen(cases, llm)
    settings = load_agent_settings(AGENT_CONFIG)
    files = _case_files(cases)
    names = _choose_cases(files.names(cases.prefix), case or [])
    label = Label(LabelKind.CHOSEN, season) if season else Label(LabelKind.HIDDEN)
    for chat, llm_settings in [_connect(name) for name in _chosen(llm)]:
        typer.echo(f"\n{chat.name}, {agent} agent, season: {season or 'hidden'}")
        setups = _setups(settings, llm_settings)
        log, records = _run_log(cases, chat.name), []
        find = _first_runs(log.read(), setups)
        if agent is AgentKind.BLIND_FIRST and not (season and all(find(one) for one in names)):
            typer.echo(
                "Stopped: first run the normal agent with a hidden season. Then use --season"
            )
            raise typer.Exit(code=1)
        investigated = (files.load(one) for one in names)
        one_agent = _make_agent(agent, chat, settings, find, guess=llm is not LLMChoice.GEMINI_TEXT)
        for record in run_cases(one_agent, investigated, label, log, setups[agent]):
            typer.echo(f"  {_describe_result(record)}")
            records.append(record)
        shown = {"agent": agent, "cases": cases, "label": label.kind, "season_shown": season or ""}
        _save_costs(records, {**llm_settings, **shown, "setup": setups[agent]})


@app.command("run-all")
def run_whole_plan(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM. Use one window for each LLM.")],
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    case: Annotated[
        list[str] | None, typer.Option(help="Only this case. Use it again for more cases.")
    ] = None,
    later: Annotated[
        bool, typer.Option("--later", help="The later runs of the second test.")
    ] = False,
) -> None:
    """Days 8 and 9: all runs in `configs/experiment.yaml`. Finished runs are skipped.

    You can stop it with Ctrl+C, and start it again later. But never start it twice at the same time
    for the same LLM.
    """
    if later:
        _require_later_frozen(cases, llm)
    else:
        _require_frozen(cases, llm)
    settings = load_agent_settings(AGENT_CONFIG)
    experiment = load_experiment_settings(_plan_file(cases, later))
    files = _case_files(cases)
    names, labels = _choose_cases(files.names(cases.prefix), case or []), _read_labels(cases)
    for name, (chat, llm_settings) in {one: _connect(one) for one in _chosen(llm)}.items():
        setups, log = _setups(settings, llm_settings), _run_log(cases, chat.name, later)
        records, plan = log.read(), plan_runs(experiment.steps, name, names, labels)
        left = left_to_do(plan, records, setups)
        typer.echo(f"\n{chat.name}: {len(plan) - len(left)} of {len(plan)} runs are finished")
        find = _first_runs(records, setups)
        agents = {kind: _make_agent(kind, chat, settings, find) for kind in AgentKind}
        # Blind first continues a run of the normal agent. Without that run, it must wait.
        possible = (run for run in left if run.agent is not AgentKind.BLIND_FIRST or find(run.case))
        investigate = _investigate(agents, files, chat.name)
        runs = run_plan(possible, investigate, setups, log, experiment.pauses, time.sleep)
        try:
            for record in runs:
                records.append(record)
                typer.echo(
                    f"  {record['agent']}, {record['season_shown'] or 'hidden'}"
                    f"  {_describe_result(record)}"
                )
                if part := finished_part(plan, records, setups):
                    _save_part(part, {**llm_settings, "cases": cases})
        except NoAnswerError as error:
            typer.echo(f"Stopped: {error}. Start this command again later, to go on")
            raise typer.Exit(code=1) from None
        typer.echo(_describe_progress(show_progress(plan, records, setups)))


@app.command("progress")
def progress(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
) -> None:
    """Days 8 and 9: how many runs are finished, and how long will the others take?"""
    settings, llms = load_agent_settings(AGENT_CONFIG), load_llm_settings(LLM_CONFIG)
    steps = load_experiment_settings(_files_of(cases).experiment).steps
    names = _case_files(cases).names(cases.prefix)
    labels = _read_labels(cases)
    for name in _chosen(LLMChoice.BOTH):
        llm_settings = getattr(llms, name).model_dump()
        records = _run_log(cases, llm_settings["model"]).read()
        table = show_progress(
            plan_runs(steps, name, names, labels), records, _setups(settings, llm_settings)
        )
        typer.echo(f"\n{llm_settings['model']}\n{_describe_progress(table)}")


def _investigate(
    agents: Mapping[AgentKind, LangGraphAgent], files: CaseFiles, llm: str
) -> Callable[[PlannedRun], AgentRun]:
    """A mistake in our own code ends only this run, not the whole night. It counts as failed."""

    def investigate(run: PlannedRun) -> AgentRun:
        try:
            return agents[run.agent].investigate(files.load(run.case), run.label)
        except Exception as error:
            problem = f"mistake in the program: {type(error).__name__}: {error}"
            return AgentRun(run.case, run.label, run.agent, llm, error=problem)

    return investigate


def _save_part(part: list[dict[str, object]], settings: dict[str, object]) -> None:
    """The log has everything already. So a problem with MLflow must not stop the other runs."""
    # The season is not the same for all of them. It is in the log.
    shown = {one: part[0][one] for one in ("agent", "label", "setup")}
    try:
        _save_costs(part, {**settings, **shown})
    except Exception as error:
        typer.echo(f"  MLflow did not save this part: {error}")


def _describe_result(record: Mapping[str, object]) -> str:
    return f"{record['case']}  {record['seconds']:.0f} s  {short_answer(record)}"


def _describe_progress(table: pd.DataFrame) -> str:
    shown = table.round({"seconds per run": 1, "hours left": 2}).to_string(index=False, na_rep="-")
    finished, planned, hours = table["finished"].sum(), table["planned"].sum(), table["hours left"]
    if hours.isna().all():
        time_left = "the first ones will show how long they take"
    else:
        about = "more than" if hours.isna().any() else "about"
        time_left = f"{about} {hours.sum():.1f} hours left"
    return f"{shown}\n{finished} of {planned} runs are finished, {time_left}"


def _read_labels(cases: CaseSet) -> Callable[[str, LabelKind], Label]:
    """The season for every case and label. This list says nothing about the causes."""
    if cases is CaseSet.NEW_FAULTS:
        return lambda _case, kind: Label(kind)  # an error, if it is not the hidden season
    labels = _files_of(cases).labels
    if not labels.exists():
        typer.echo("Stopped: there are no labels yet. Make them with: uv run dvc repro")
        raise typer.Exit(code=1)
    table = pd.read_csv(labels, keep_default_na=False)
    return lambda case, kind: find_label(table, case, kind)


def _first_runs(
    records: list[dict[str, object]], setups: Mapping[AgentKind, str]
) -> Callable[[str], Mapping[str, object] | None]:
    """For the blind-first agent: how did the normal agent answer when the season was hidden?"""
    return lambda case: find_first_run(records, case, setups[AgentKind.NORMAL])


def _choose_cases(names: list[str], wanted: list[str]) -> list[str]:
    """All cases, or only the wanted ones."""
    unknown = sorted(set(wanted) - set(names))
    if names and not unknown:
        return wanted or names
    problem = f"there is no {', '.join(unknown)} here" if names else "there are no cases yet"
    advice = f"Use one of: {', '.join(names)}" if names else "Build them with: uv run dvc repro"
    typer.echo(f"Stopped: {problem}. {advice}")
    raise typer.Exit(code=1)


def _save_costs(records: list[dict[str, object]], settings: dict[str, object]) -> None:
    """Show what these runs cost, and save it in MLflow together with the texts."""
    summary = summarise_runs(records)
    typer.echo(f"  {summary}")
    MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES).log_run(
        experiment="agent-runs",
        name=f"{settings['agent']} {records[0]['llm']} {settings['label']}",
        settings=settings,
        numbers=summary,
        files=[AGENT_CONFIG],
    )


@app.command("show-run")
def show_run(
    case: Annotated[str, typer.Argument(help="For example practice_001.")],
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    agent: Annotated[AgentKind | None, typer.Option(help="Only this agent.")] = None,
) -> None:
    """Read the runs of one case from start to end: one for each LLM, agent and season."""
    runs = [
        record
        for record in first_runs(_read_logs(cases))
        if record["case"] == case and agent in (None, record["agent"])
    ]
    if not runs:
        typer.echo(f"There is no run of {case} yet")
        raise typer.Exit(code=1)
    for record in runs:
        typer.echo(f"\n{describe_run(record)}\n")


@app.command("score")
def score(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    every_run: Annotated[bool, typer.Option(help="Count repeated runs too.")] = False,
) -> None:
    """Compare the saved runs with the truth. Of repeated runs, only the first one counts."""
    settings = load_case_settings(_files_of(cases).cases)
    files = CaseFiles(settings.cases.folder)
    records = _read_logs(cases)
    if not records:
        typer.echo("There are no runs yet")
        raise typer.Exit(code=1)
    simple = simple_records(map(files.load, files.names(cases.prefix)), settings.rule_tolerance)
    counted = newest_runs(records) if every_run else first_runs(records)
    scores = score_runs([*counted, *simple], files.load_truth())
    if not every_run:
        track_scores(scores, MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES))
    typer.echo(f"\n{describe_scores(scores, compare_repeats(records))}")


@app.command("make-results")
def make_all_results(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.MAIN,
) -> None:
    """Days 9 and 10: all tables and the figure of the label effect. Every planned run must exist.

    So nobody sees a part of the results, and then changes something.
    """
    records = _read_complete_runs(cases)
    settings = load_case_settings(_files_of(cases).cases)
    files = CaseFiles(settings.cases.folder)
    names = files.names(cases.prefix)
    truth = files.load_truth()
    results = make_results(
        records,
        simple_records(map(files.load, names), settings.rule_tolerance),
        truth[truth["case"].isin(names)],
        load_result_settings(_files_of(cases).results),
    )
    for name, table in results.items():
        save_table(TABLES / cases / f"{name}.csv", table)
    effects = results["label_effect"]
    main = (effects["cases"] == ALL_CASES) & (effects["outcome"] == MAIN_OUTCOME)
    figure = draw_label_effects(effects[main], FIGURES / cases / "label_effect.pdf")
    track_results(results, cases, MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES))
    typer.echo(f"\n{results['predictions'].to_string(index=False)}")
    typer.echo(f"\nSaved {len(results)} tables in {TABLES / cases}, and {figure}")


@app.command("run-outside")
def run_outside_agent(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM. Use one window for each LLM.")],
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    case: Annotated[
        list[str] | None, typer.Option(help="Only this case. Use it again for more cases.")
    ] = None,
) -> None:
    """After Day 9: a ready-made agent (smolagents) on our cases. Finished runs are skipped."""
    _require_outside_frozen(cases, llm)
    _refuse_text_model(llm)
    settings, texts = load_outside_agent_settings(OUTSIDE_CONFIG), load_agent_settings(AGENT_CONFIG)
    files = _case_files(cases)
    names, labels = _choose_cases(files.names(cases.prefix), case or []), _read_labels(cases)
    from whyfail.adapters import smolagents_agent  # it needs some seconds to load
    from whyfail.adapters.python_box import PythonBox

    for name in _chosen(llm):
        chat, llm_settings = _connect(name, settings.local)
        setups = _outside_setups(settings, texts, llm_settings)
        agent = smolagents_agent.SmolagentsAgent(
            chat,
            texts,
            settings.agent,
            lambda: PythonBox(settings.box.folder, settings.box.seconds),
        )
        log = _outside_log(cases, chat.name)
        records, plan = log.read(), plan_runs([_outside_step(settings, cases)], name, names, labels)
        left = left_to_do(plan, records, setups)
        typer.echo(f"\n{chat.name}: {len(plan) - len(left)} of {len(plan)} runs are finished")
        investigate = _investigate({OutsideAgent.SMOLAGENTS: agent}, files, chat.name)
        try:
            for record in run_plan(left, investigate, setups, log, settings.pauses, time.sleep):
                records.append(record)
                season = record["season_shown"] or "hidden"
                typer.echo(f"  {season}  {_describe_result(record)}")
        except NoAnswerError as error:
            typer.echo(f"Stopped: {error}. Start this command again later, to go on")
            raise typer.Exit(code=1) from None
        typer.echo(_describe_progress(show_progress(plan, records, setups)))


def _outside_step(settings: OutsideAgentSettings, cases: CaseSet = CaseSet.MAIN) -> RunStep:
    only_hidden = cases is CaseSet.NEW_FAULTS
    labels = (LabelKind.HIDDEN,) if only_hidden else tuple(settings.labels)
    return RunStep((OutsideAgent.SMOLAGENTS,), labels, tuple(_chosen(LLMChoice.BOTH)))


def _outside_setups(
    settings: OutsideAgentSettings, texts: AgentSettings, llm_settings: dict[str, object]
) -> dict[OutsideAgent, str]:
    """A code for the texts, the limits, the connection and the box, like for our own agents."""
    from whyfail.adapters import smolagents_agent  # it needs some seconds to load

    said = everything_said_outside(texts, settings.agent)
    parts = [settings.box.folder / name for name in BOX_FILES]
    code = [fingerprint(path) for path in [*parts, Path(smolagents_agent.__file__)]]
    versions = package_versions(["smolagents"])
    return {OutsideAgent.SMOLAGENTS: setup_name(said, versions, code, llm_settings)}


def _require_later_frozen(cases: CaseSet, llm: LLMChoice) -> None:
    """The later runs of the second test need all frozen setups before them, and their own one."""
    if cases is not CaseSet.NEW_LEAGUES:
        typer.echo(f"Stopped: there are no later runs for the {cases} cases")
        raise typer.Exit(code=1)
    _require_frozen(cases, llm)
    _require_outside_frozen(CaseSet.MAIN, llm)
    _compare_with_frozen(
        TABLES / OUTSIDE / cases,
        lambda: _files_and_packages(NEW_LEAGUES / "later_freeze.yaml"),
        "the plan of the later runs is not frozen"
        " (uv run whyfail freeze-outside --cases new_leagues)",
    )


def _require_outside_frozen(cases: CaseSet, llm: LLMChoice) -> None:
    """For the main cases, it needs the setup of the main runs and its own one."""
    if cases is CaseSet.NEW_LEAGUES:
        _require_later_frozen(cases, llm)
        return
    if cases is CaseSet.NEW_FAULTS:
        _require_frozen(cases, llm)
        _require_outside_frozen(CaseSet.MAIN, llm)
        return
    if cases is not CaseSet.MAIN:
        return
    _require_frozen(cases, llm)
    _compare_with_frozen(
        TABLES / OUTSIDE,
        lambda: _files_and_packages(OUTSIDE_FREEZE_CONFIG),
        "the outside agent is not frozen, so it may not see the main cases"
        " (uv run whyfail freeze-outside)",
    )


@app.command("score-outside")
def score_outside_agent(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
) -> None:
    """How many answers of the ready-made agent are right, next to our own agents?"""
    outside = [record for llm in _logs_in(RUN_LOGS / OUTSIDE / cases) for record in llm]
    if not outside:
        typer.echo("There are no runs yet")
        raise typer.Exit(code=1)
    truth = _case_files(cases).load_truth()
    typer.echo(f"\n{count_with_others(outside, _read_logs(cases), truth).to_string(index=False)}")


@app.command("write-checks")
def write_own_checks(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM.")],
    try_out: Annotated[
        str, typer.Option(help="Only to test the prompt: the name of a folder for this try.")
    ] = "",
) -> None:
    """Stage 2: an LLM writes its own checks, in several sessions. It sees no case.

    Every session is saved once. Start the command again to go on after a break.
    """
    _refuse_text_model(llm)
    settings = load_own_check_settings(OWN_CHECKS_CONFIG)
    folder = RUN_LOGS / f"{OWN_CHECKS}_tries" / try_out if try_out else _own_rules()
    for name in _chosen(llm):
        chat, llm_settings = _connect(name, settings.local)
        typer.echo(f"\n{chat.name} writes rules in {settings.sessions} sessions")
        for session in range(1, settings.sessions + 1):
            if _session_file(folder, chat.name, session).exists():
                typer.echo(f"Session {session} was finished before")
                continue
            typer.echo(f"Session {session} starts")
            _write_one_session(chat, llm_settings, settings, session, folder)
        typer.echo(f"All sessions: {len(_load_rules(folder, chat.name))} different rules stay")


def _own_rules() -> Path:
    return RESULTS / OWN_CHECKS / "sessions"


def _session_file(folder: Path, llm: str, session: int) -> Path:
    return folder / f"{file_name(f'{llm}_{session}')}.json"


def _write_one_session(
    chat: ChatModel,
    llm_settings: Mapping[str, object],
    settings: OwnCheckSettings,
    session: int,
    folder: Path,
) -> None:
    innings, balls = _load_normal_matches(settings)
    examples = show_examples(innings, balls, settings.examples, session, settings.seed)
    runner = _rule_runner(settings)
    try:
        tested, stats = write_rules(
            chat, settings.writing, runner, innings, balls, examples, _print_rule
        )
    except ChatError as error:
        typer.echo(f"Stopped: {error}. This session was not saved. Start the command again")
        raise typer.Exit(code=1) from None
    content = {
        "llm": chat.name,
        "session": session,
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": {**llm_settings, "task": settings.writing.task(examples)},
        "stats": asdict(stats),
        "rules": [asdict(one) for one in tested],
    }
    path = save_json(folder, _session_file(folder, chat.name, session).stem, content)
    kept = sum(one.kept for one in tested)
    MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES).log_run(
        experiment="own-checks",
        name=f"{chat.name} {folder.name} {session}",
        settings={"wanted": settings.wanted, "largest_share": settings.largest_share},
        numbers={"kept": float(kept), "written": float(len(tested)), **_as_floats(stats)},
        files=[OWN_CHECKS_CONFIG, path],
    )
    typer.echo(f"Session {session} is finished: {kept} of {len(tested)} rules stay")


def _print_rule(one: TestedRule) -> None:
    share = "not tested" if one.share is None else f"{one.share:.1%} break it"
    result = "stays " if one.kept else "thrown"
    typer.echo(f"  {result} {one.rule.group:12} {one.rule.name}: {share}")


def _as_floats(stats: RunStats) -> dict[str, float]:
    return {name: float(value) for name, value in asdict(stats).items()}


def _load_normal_matches(settings: OwnCheckSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Old matches of all four leagues, from before every case."""
    old = load_case_settings(CASE_CONFIG)
    new = load_case_settings(_files_of(CaseSet.NEW_LEAGUES).cases)
    data = load_new_league_settings(NEW_LEAGUES / "data.yaml")
    return choose_normal_matches(
        {**_load_leagues(old), **_load_leagues(new, data)},
        {**old.old_models, **new.old_models},
        settings.matches_per_league,
        settings.seed,
    )


def _rule_runner(settings: OwnCheckSettings) -> BoxRuleRunner:
    return BoxRuleRunner(lambda: PythonBox(settings.box.folder, settings.box.seconds))


def _load_rules(folder: Path, llm: str) -> list[Rule]:
    """The rules that stayed in any session. Every session must be there."""
    sessions = []
    for session in range(1, load_own_check_settings(OWN_CHECKS_CONFIG).sessions + 1):
        path = _session_file(folder, llm, session)
        if not path.exists():
            typer.echo(f"Stopped: {path} is not there. First: uv run whyfail write-checks")
            raise typer.Exit(code=1)
        saved = json.loads(path.read_text(encoding="utf-8"))["rules"]
        sessions.append([TestedRule(**{**one, "rule": Rule(**one["rule"])}) for one in saved])
    return join_sessions(sessions)


@app.command("freeze-own")
def freeze_own_checks() -> None:
    """Stage 2, day 3: save a fingerprint of the checks of both LLMs and of their run plan.

    It needs all frozen setups before it. After this, the real cases can run with own checks.
    """
    folder = TABLES / OWN_CHECKS
    _refuse_second_freeze(folder)
    _require_all_others_frozen(LLMChoice.BOTH)
    for llm in (LLMChoice.LOCAL, LLMChoice.GEMINI):
        _load_rules(_own_rules(), getattr(load_llm_settings(LLM_CONFIG), llm).model)
    path = _save_frozen(folder, _own_setup())
    typer.echo(f"Saved in {path}. From now on, the real cases can run with own checks")


def _own_setup() -> dict[str, object]:
    return {
        **_files_and_packages(OWN_CHECKS_CONFIG.parent / "freeze.yaml"),
        "checks": fingerprint_of_folder(_own_rules()),
    }


def _require_all_others_frozen(llm: LLMChoice) -> None:
    for cases in OWN_FREEZE_LISTS:
        _require_frozen(cases, llm)
    _require_outside_frozen(CaseSet.MAIN, llm)


def _require_own_frozen(llm: LLMChoice) -> None:
    _require_all_others_frozen(llm)
    _compare_with_frozen(
        TABLES / OWN_CHECKS,
        _own_setup,
        "the real cases are locked until the freeze (uv run whyfail freeze-own)",
    )


@app.command("run-own")
def run_with_own_checks(
    llm: Annotated[LLMChoice, typer.Option(help="Which LLM.")],
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
    rules: Annotated[
        Path | None, typer.Option(help="Another folder with rules, for example of a try-out.")
    ] = None,
    case: Annotated[
        list[str] | None, typer.Option(help="Only this case. Use it again for more cases.")
    ] = None,
) -> None:
    """Stage 2: the guided agent and one prompt, both with the checks that the LLM wrote.

    Finished runs are skipped. The real cases are the ones in `configs/own_checks/runs.yaml`.
    """
    _refuse_text_model(llm)
    plan = load_own_run_settings(OWN_CHECKS_CONFIG.parent / "runs.yaml")
    is_real = cases not in (CaseSet.PRACTICE, CaseSet.TOY)
    if is_real and (cases not in plan.cases or rules):
        typer.echo(f"Stopped: this is not in the plan for the {cases} cases")
        raise typer.Exit(code=1)
    if is_real:
        _require_own_frozen(llm)
    settings, texts = load_own_check_settings(OWN_CHECKS_CONFIG), load_agent_settings(AGENT_CONFIG)
    files = _case_files(cases)
    names = _choose_cases(files.names(cases.prefix), plan.cases.get(cases) or [])
    names = _choose_cases(names, case or [])
    for name in _chosen(llm):
        chat, llm_settings = _connect(name)
        own, seasons = _load_rules(rules or _own_rules(), chat.name), _seasons_to_guess()
        setups = _own_setups(own, texts, llm_settings)
        runner = _rule_runner(settings)
        agents = {
            one: LangGraphAgent(OwnCheckSteps(one, chat, texts, seasons, own, runner))
            for one in OwnAgent
        }
        log = _own_log(cases, chat.name)
        records, planned = log.read(), _plan_own_runs(name, names)
        left = left_to_do(planned, records, setups)
        finished = len(planned) - len(left)
        typer.echo(f"\n{chat.name}: {len(own)} rules, {finished} of {len(planned)} done")
        investigate = _investigate(agents, files, chat.name)
        try:
            for record in run_plan(left, investigate, setups, log, plan.pauses, time.sleep):
                if is_real:  # nobody reads the answers before Day 4
                    state = "problem" if record["error"] else "saved"
                    typer.echo(f"  {record['case']}  {record['agent']}  {state}")
                else:
                    typer.echo(f"  {_describe_result(record)}  ({record['agent']})")
        except NoAnswerError as error:
            typer.echo(f"Stopped: {error}. Start this command again later, to go on")
            raise typer.Exit(code=1) from None


def _own_setups(
    rules: list[Rule], texts: AgentSettings, llm_settings: dict[str, object]
) -> dict[OwnAgent, str]:
    return {
        one: setup_name(everything_said_with(one, rules, texts), llm_settings) for one in OwnAgent
    }


def _plan_own_runs(llm: LLMChoice, names: list[str]) -> list[PlannedRun]:
    step = RunStep(tuple(OwnAgent), (LabelKind.HIDDEN,), (llm,))
    return plan_runs([step], llm, names, lambda _case, kind: Label(kind))


def _own_log(cases: CaseSet, llm: str) -> JsonlRunLog:
    return JsonlRunLog(RUN_LOGS / OWN_CHECKS / cases / f"{file_name(llm)}.jsonl")


@app.command("score-own")
def score_own_checks(
    cases: Annotated[CaseSet, typer.Option(help="`practice` or `toy`.")] = CaseSet.PRACTICE,
) -> None:
    """How many answers are right with own checks, next to our other agents? Newest rules only."""
    if cases not in (CaseSet.PRACTICE, CaseSet.TOY):
        typer.echo("Stopped: the answers on the real cases stay closed until day 4")
        raise typer.Exit(code=1)
    newest = []
    for records in _logs_in(RUN_LOGS / OWN_CHECKS / cases):
        newest += newest_runs(records)
    if not newest:
        typer.echo("There are no runs yet")
        raise typer.Exit(code=1)
    truth = _case_files(cases).load_truth()
    typer.echo(f"\n{count_with_others(newest, _read_logs(cases), truth).to_string(index=False)}")


@app.command("make-new-fault-results")
def make_new_fault_results() -> None:
    """Stage 2, day 4: all ways on the new faults, and on the cases where only the game has changed.

    Every planned run must exist. Until then, this shows nothing.
    """
    plan = load_own_run_settings(OWN_CHECKS_CONFIG.parent / "runs.yaml")
    own = {cases: _read_complete_own_runs(cases, plan) for cases in map(CaseSet, plan.cases)}
    new = CaseSet.NEW_FAULTS
    records = [*_read_complete_runs(new), *_read_complete_outside_runs(new), *own[new]]
    truth = _case_files(new).load_truth()
    rules = load_result_settings(_files_of(new).results)
    more = load_result_settings(OWN_CHECKS_CONFIG.parent / "results.yaml")
    rules = replace(rules, comparisons=(*rules.comparisons, *more.comparisons))
    results = make_results(records, [], truth, rules)
    results["by_fault"] = right_by_fault(score_runs(records, truth), truth)
    real = [cases for cases in own if cases is not new]
    results["real_changes"] = right_on_real_changes(
        [
            ([*_read_all_other_runs(cases), *own[cases]], _case_files(cases).load_truth())
            for cases in real
        ],
        {name for cases in real for name in plan.cases[cases]},
    )
    folder = TABLES / OUTSIDE / new
    names = [name for name in (*OUTSIDE_TABLES, "by_fault", "real_changes") if len(results[name])]
    for name in names:
        save_table(folder / f"{name}.csv", results[name])
    track_results(results, f"{OUTSIDE} {new}", MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES))
    typer.echo(f"\n{results['predictions'].to_string(index=False)}")
    typer.echo(f"\nSaved {len(names)} tables in {folder}")


def _read_all_other_runs(cases: CaseSet) -> list[dict[str, object]]:
    """The four older ways. In the second test, two of them came with the later runs."""
    later = _read_complete_runs(cases, later=True) if cases is CaseSet.NEW_LEAGUES else []
    return [*_read_complete_runs(cases), *later, *_read_complete_outside_runs(cases)]


def _read_complete_own_runs(cases: CaseSet, plan: OwnRunSettings) -> list[dict[str, object]]:
    texts, llms = load_agent_settings(AGENT_CONFIG), load_llm_settings(LLM_CONFIG)
    names, complete = plan.cases[cases] or _case_files(cases).names(cases.prefix), []
    for llm in _chosen(LLMChoice.BOTH):
        llm_settings = getattr(llms, llm).model_dump()
        rules = _load_rules(_own_rules(), llm_settings["model"])
        setups = _own_setups(rules, texts, llm_settings)
        records = _own_log(cases, llm_settings["model"]).read()
        if left := left_to_do(_plan_own_runs(llm, names), records, setups):
            typer.echo(f"Stopped: {len(left)} {cases} runs with own checks are missing ({llm})")
            raise typer.Exit(code=1)
        complete += [one for one in records if one["setup"] == setups[one["agent"]]]
    return complete


@app.command("make-outside-results")
def make_outside_results(
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.MAIN,
) -> None:
    """The ready-made agent next to our own agents. Every planned run must exist, for all of them.

    The tables have their own folder, so the main results never change.
    """
    records = [*_read_complete_runs(cases), *_read_complete_outside_runs(cases)]
    rules = OUTSIDE_RESULT_CONFIG
    if cases is CaseSet.NEW_LEAGUES:
        records += _read_complete_runs(cases, later=True)
        rules = NEW_LEAGUES / "later_results.yaml"
    files = _case_files(cases)
    truth = files.load_truth()
    truth = truth[truth["case"].isin(files.names(cases.prefix))]
    results = make_results(records, [], truth, load_result_settings(rules))
    folder = TABLES / OUTSIDE / cases
    for name in OUTSIDE_TABLES:
        save_table(folder / f"{name}.csv", results[name])
    track_results(results, f"{OUTSIDE} {cases}", MlflowTracker(MLFLOW_DATABASE, MLFLOW_FILES))
    typer.echo(f"\n{results['predictions'].to_string(index=False)}")
    typer.echo(f"\nSaved {len(OUTSIDE_TABLES)} tables in {folder}")


@app.command("make-paper")
def make_paper() -> None:
    """Day 10: the tables (CSV and LaTeX) and the figures of the paper, from the saved results.

    It needs the tables of `make-results`, `make-outside-results` (both tests) and
    `make-new-fault-results`.
    """
    settings = load_paper_settings(PAPER_CONFIG)
    main, second = TABLES / CaseSet.MAIN, TABLES / CaseSet.NEW_LEAGUES
    outside, later = TABLES / OUTSIDE / CaseSet.MAIN, TABLES / OUTSIDE / CaseSet.NEW_LEAGUES
    new = TABLES / OUTSIDE / CaseSet.NEW_FAULTS
    answers = {
        MAIN: pd.read_csv(outside / "right_answers.csv"),
        SECOND: pd.read_csv(later / "right_answers.csv"),
    }
    on_new_faults = pd.read_csv(new / "right_answers.csv")
    tables = make_paper_tables(
        answers,
        {
            MAIN: pd.read_csv(main / "comparisons.csv"),
            SECOND: pd.read_csv(second / "comparisons.csv"),
            OUTSIDE: pd.read_csv(outside / "comparisons.csv"),
            "later": pd.read_csv(later / "comparisons.csv"),
            "new_faults": pd.read_csv(new / "comparisons.csv"),
            "after": _compare_after_the_results(settings),
        },
        pd.read_csv(main / "wrong_answers.csv"),
        pd.read_csv(main / "label_effect.csv"),
        settings,
    )
    real = pd.read_csv(new / "real_changes.csv")
    tables["new_faults"] = new_faults(on_new_faults, real, settings)
    tables["new_fault_types"] = new_fault_types(pd.read_csv(new / "by_fault.csv"), settings)
    for name, table in tables.items():
        save_table(TABLES / PAPER / f"{name}.csv", table)
        save_latex(TABLES / PAPER / f"{name}.tex", table)
        typer.echo(f"\n{name}\n{table.to_string(index=False)}")
    folder = FIGURES / PAPER
    names = list(settings.agents.values())
    shares = shares_for_figure({**answers, THIRD: on_new_faults}, settings)
    draw_right_causes(shares, folder / "right_causes.pdf", names)
    effects = pd.read_csv(outside / "label_effect.csv")
    shown = effects_for_figure(effects, settings)
    draw_label_effects(shown, folder / "label_effect.pdf", settings.agents)
    _draw_seasons(folder / "direction_by_season.pdf")
    typer.echo(f"\nSaved {len(tables)} tables in {TABLES / PAPER}, and 3 figures in {folder}")


def _compare_after_the_results(settings: PaperSettings) -> pd.DataFrame:
    """The comparisons that nobody planned before the results."""
    truth = _case_files(CaseSet.MAIN).load_truth()
    finished = [one for one in _read_complete_runs(CaseSet.MAIN) if not one["error"]]
    every = score_rounds(finished, truth)
    return compare_sets(every[every["time"] == 1], settings.after_the_results)


def _draw_seasons(path: Path) -> None:
    """Both leagues, with the old model that learned until the same season."""
    drift = pd.read_csv(TABLES / "drift.csv")
    shown = drift[(drift["model"] == LightGBMModel.name) & (drift["period"] == "season")]
    last = shown[shown["league"] == "BPL"]["old_until"].iloc[0]
    tables = [
        shown[(shown["league"] == league) & (shown["old_until"] == last)]
        for league in ("IPL", "BPL")
    ]
    rule_change = load_score_model_settings(SCORE_MODEL_CONFIG).drift.rule_change
    draw_directions(tables, rule_change, path)


@app.command("show-outside")
def show_outside_run(
    case: Annotated[str, typer.Argument(help="For example practice_001.")],
    cases: Annotated[CaseSet, typer.Option(help="Which test cases.")] = CaseSet.PRACTICE,
) -> None:
    """Read the runs of the ready-made agent on one case: its thoughts, its code and its output."""
    logs = _logs_in(RUN_LOGS / OUTSIDE / cases)
    runs = [one for records in logs for one in first_runs(records) if one["case"] == case]
    if not runs:
        typer.echo(f"There is no run of {case} yet")
        raise typer.Exit(code=1)
    for record in runs:
        typer.echo(f"\n{describe_run(record)}\n")


def _read_complete_runs(cases: CaseSet, later: bool = False) -> list[dict[str, object]]:
    """The runs of both LLMs with the present texts and settings. Stop if one is missing."""
    settings, llms = load_agent_settings(AGENT_CONFIG), load_llm_settings(LLM_CONFIG)
    steps = load_experiment_settings(_plan_file(cases, later)).steps
    names = _case_files(cases).names(cases.prefix)
    labels, complete = _read_labels(cases), []
    for llm in _chosen(LLMChoice.BOTH):
        llm_settings = getattr(llms, llm).model_dump()
        setups = _setups(settings, llm_settings)
        records = _run_log(cases, llm_settings["model"], later).read()
        if left := left_to_do(plan_runs(steps, llm, names, labels), records, setups):
            typer.echo(f"Stopped: {len(left)} runs of {llm_settings['model']} are missing")
            raise typer.Exit(code=1)
        complete += [one for one in records if one["setup"] == setups.get(one["agent"])]
    return complete


def _read_complete_outside_runs(cases: CaseSet) -> list[dict[str, object]]:
    settings, texts = load_outside_agent_settings(OUTSIDE_CONFIG), load_agent_settings(AGENT_CONFIG)
    llms = load_llm_settings(LLM_CONFIG)
    names, labels, complete = _case_files(cases).names(cases.prefix), _read_labels(cases), []
    for llm in _chosen(LLMChoice.BOTH):
        own = getattr(llms, llm)
        if llm is LLMChoice.LOCAL:
            own = own.model_copy(update=settings.local)
        setups = _outside_setups(settings, texts, own.model_dump())
        records = _outside_log(cases, own.model).read()
        plan = plan_runs([_outside_step(settings, cases)], llm, names, labels)
        if left := left_to_do(plan, records, setups):
            typer.echo(
                f"Stopped: {len(left)} runs of the outside agent with {own.model} are missing"
            )
            raise typer.Exit(code=1)
        complete += [one for one in records if one["setup"] == setups[OutsideAgent.SMOLAGENTS]]
    return complete


def _chosen(llm: LLMChoice) -> list[LLMChoice]:
    return [LLMChoice.LOCAL, LLMChoice.GEMINI] if llm is LLMChoice.BOTH else [llm]


def _connect(
    llm: LLMChoice, local_changes: Mapping[str, int] | None = None
) -> tuple[ChatModel, dict[str, object]]:
    """One LLM with its settings, ready to use. Without it, the program stops with a message."""
    settings = load_llm_settings(LLM_CONFIG)
    try:
        if llm is LLMChoice.LOCAL:
            own = settings.local.model_copy(update=local_changes)
            local = OllamaChat(own)
            local.load()
            return local, own.model_dump()
        key = read_gemini_key(ENV_FILE)
    except (ChatError, MissingKeyError) as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None
    if llm is LLMChoice.GEMINI:
        return GeminiLiveChat(settings.gemini, key), settings.gemini.model_dump()
    return GeminiTextChat(settings.gemini_text, key), settings.gemini_text.model_dump()


def _setups(settings: AgentSettings, llm_settings: dict[str, object]) -> dict[AgentKind, str]:
    """A code for every agent. If its texts or the LLM settings change, old runs do not count."""
    return {kind: setup_name(everything_said(kind, settings), llm_settings) for kind in AgentKind}


def _make_agent(
    kind: AgentKind,
    chat: ChatModel,
    settings: AgentSettings,
    first_runs: Callable[[str], Mapping[str, object] | None],
    guess: bool = True,
) -> LangGraphAgent:
    """At the end, the agent guesses one of the seasons in our data.

    The text model does not, because it has only 20 requests per day.
    """
    names = _seasons_to_guess() if guess else []
    return LangGraphAgent(AgentSteps(kind, chat, settings, names, first_runs))


def _seasons_to_guess() -> list[str]:
    seasons = pd.read_csv(TABLES / "season_averages.csv")[["league", "season"]].to_numpy()
    return [f"{league} {season}" for league, season in seasons]


def _run_log(cases: CaseSet, llm: str, later: bool = False) -> JsonlRunLog:
    """The later runs have their own folder, so the first results of the second test stay."""
    folder = f"{cases}_{LATER}" if later else cases
    return JsonlRunLog(RUN_LOGS / folder / f"{file_name(llm)}.jsonl")


def _outside_log(cases: CaseSet, llm: str) -> JsonlRunLog:
    return JsonlRunLog(RUN_LOGS / OUTSIDE / cases / f"{file_name(llm)}.jsonl")


def _read_logs(cases: CaseSet) -> list[dict[str, object]]:
    return [record for records in _logs_in(RUN_LOGS / cases) for record in records]


def _logs_in(folder: Path) -> list[list[dict[str, object]]]:
    """One list of runs for each LLM."""
    return [JsonlRunLog(file).read() for file in sorted(folder.glob("*.jsonl"))]


def _load_leagues(settings: CaseSettings, data: DataSettings | None = None) -> dict[str, League]:
    """Two leagues with their old models: IPL and BPL, or the leagues in `data`."""
    model_settings = load_score_model_settings(SCORE_MODEL_CONFIG)
    data = data or load_data_settings(DATA_CONFIG)
    balls = ParquetStore(data.processed_folder).load("balls")
    main_model = _main_models(model_settings)[0]
    matches = _load_matches(model_settings, data)
    return make_leagues(matches, balls, main_model, settings.old_models)


def _load_matches(settings: ScoreModelSettings, data: DataSettings | None = None) -> pd.DataFrame:
    """All first innings, with the inputs of the score model."""
    store = ParquetStore((data or load_data_settings(DATA_CONFIG)).processed_folder)
    return add_averages(store.load("innings"), settings.prior_matches)


def _main_models(settings: ScoreModelSettings) -> list[ScoreModel]:
    """The model of the study, and a simple one as a second opinion."""
    return [LightGBMModel(settings.seed, **settings.lightgbm), LinearModel()]

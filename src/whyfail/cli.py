"""The commands of the study. This file reads the configs and connects everything."""

import itertools
import sys
from collections.abc import Mapping
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from whyfail.adapters.case_files import CaseFiles, CasesExistError
from whyfail.adapters.cricsheet_source import CricsheetSource, SourceError
from whyfail.adapters.gemini_live_chat import GeminiLiveChat
from whyfail.adapters.mlflow_tracker import MlflowTracker
from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.plots import draw_drift
from whyfail.adapters.result_files import save_json, save_table, update_table
from whyfail.adapters.score_models import AverageModel, LightGBMModel, LinearModel
from whyfail.adapters.settings import (
    CaseSettings,
    CheckSettings,
    LLMSettings,
    MissingKeyError,
    ScoreModelSettings,
    load_case_settings,
    load_data_settings,
    load_llm_settings,
    load_quiz,
    load_score_model_settings,
    read_gemini_key,
)
from whyfail.application.build_cases import (
    CaseBuilder,
    build_cases,
    plan_main_cases,
    truth_table,
)
from whyfail.application.case_report import describe_cases, summarise_cases, track_cases
from whyfail.application.check_llm import make_call_tests, run_call_tests
from whyfail.application.choose_model import (
    Try,
    all_combinations,
    compare_tries,
    input_importance,
)
from whyfail.application.half_seasons import find_half_seasons, table_of_halves
from whyfail.application.hand_check import describe_match, pick_matches
from whyfail.application.leagues import League, make_leagues
from whyfail.application.llm_report import LLMReport
from whyfail.application.match_bugs import CannotCopyError
from whyfail.application.measure_drift import describe_drift, measure_drift, track_drift
from whyfail.application.memory_quiz import run_quiz
from whyfail.application.ports import ChatError, ChatModel, ScoreModel
from whyfail.application.prepare_data import DataError, Names, prepare, season_averages
from whyfail.application.try_pairs import describe_pairs, track_pairs, try_pairs
from whyfail.domain.features import add_averages

DATA_CONFIG = Path("configs/data.yaml")
LLM_CONFIG = Path("configs/llms.yaml")
SCORE_MODEL_CONFIG = Path("configs/score_model.yaml")
CASE_CONFIG = Path("configs/cases.yaml")
ENV_FILE = Path(".env")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")
CHECK_TABLE = TABLES / "llm_check.csv"
CHECK_DETAILS = Path("results/runs/llm_check")
MLFLOW_DATABASE = Path("mlflow.db")
MLFLOW_FILES = Path("mlruns")

app = typer.Typer(no_args_is_help=True, add_completion=False)


class LLMChoice(StrEnum):
    LOCAL = "local"
    GEMINI = "gemini"
    BOTH = "both"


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
    settings = load_llm_settings(LLM_CONFIG)
    failed = False
    if llm in (LLMChoice.LOCAL, LLMChoice.BOTH):
        failed |= not _check_local(settings, model)
    if llm in (LLMChoice.GEMINI, LLMChoice.BOTH):
        failed |= not _check_gemini(settings)
    if failed:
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
        matches = [
            match
            for league, source in settings.sources.items()
            for match in CricsheetSource(league, source.file, source.sha256).read()
        ]
        data = prepare(matches, Names(settings.teams, settings.venues))
    except (SourceError, DataError) as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(code=1) from None

    store = ParquetStore(settings.processed_folder)
    store.save("balls", data.balls)
    store.save("innings", data.innings)
    averages = season_averages(data.innings)
    save_table(TABLES / "matches_kept.csv", data.counts)
    save_table(TABLES / "season_averages.csv", averages)

    typer.echo(f"\nMatches\n{data.counts.to_string(index=False)}")
    typer.echo(f"\nAverage first innings\n{averages.to_string(index=False)}")
    typer.echo(
        f"\nSaved {len(data.innings)} innings and {len(data.balls)} balls"
        f" in {settings.processed_folder}, and two tables in {TABLES}"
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
    practice, impossible = build_cases(
        cases.practice, builder, "practice", cases.practice_seed, only_sure=False
    )
    if len(impossible):
        typer.echo(f"Stopped: impossible practice cases\n{impossible.to_string(index=False)}")
        raise typer.Exit(code=1)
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


def _load_leagues(settings: CaseSettings) -> dict[str, League]:
    """Both leagues with their old models."""
    model_settings = load_score_model_settings(SCORE_MODEL_CONFIG)
    balls = ParquetStore(load_data_settings(DATA_CONFIG).processed_folder).load("balls")
    main_model = _main_models(model_settings)[0]
    return make_leagues(_load_matches(model_settings), balls, main_model, settings.old_models)


def _load_matches(settings: ScoreModelSettings) -> pd.DataFrame:
    """All first innings, with the inputs of the score model."""
    store = ParquetStore(load_data_settings(DATA_CONFIG).processed_folder)
    return add_averages(store.load("innings"), settings.prior_matches)


def _main_models(settings: ScoreModelSettings) -> list[ScoreModel]:
    """The model of the study, and a simple one as a second opinion."""
    return [LightGBMModel(settings.seed, **settings.lightgbm), LinearModel()]

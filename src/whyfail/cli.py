"""The commands of the study. This file reads the configs and connects everything."""

import sys
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from whyfail.adapters.gemini_live_chat import GeminiLiveChat
from whyfail.adapters.ollama_chat import OllamaChat
from whyfail.adapters.result_files import save_json, update_table
from whyfail.adapters.settings import (
    CheckSettings,
    LLMSettings,
    MissingKeyError,
    load_llm_settings,
    load_quiz,
    read_gemini_key,
)
from whyfail.application.check_llm import make_call_tests, run_call_tests
from whyfail.application.llm_report import LLMReport
from whyfail.application.memory_quiz import run_quiz
from whyfail.application.ports import ChatError, ChatModel

LLM_CONFIG = Path("configs/llms.yaml")
ENV_FILE = Path(".env")
CHECK_TABLE = Path("results/tables/llm_check.csv")
CHECK_DETAILS = Path("results/runs/llm_check")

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
    _report(chat, settings.check, gpu_share)
    return True


def _check_gemini(settings: LLMSettings) -> bool:
    typer.echo(f"\n{settings.gemini.model}:")
    try:
        chat = GeminiLiveChat(settings.gemini, read_gemini_key(ENV_FILE))
    except MissingKeyError as error:
        typer.echo(f"  {error}")
        return False
    _report(chat, settings.check, gpu_share=None)
    return True


def _report(chat: ChatModel, check: CheckSettings, gpu_share: float | None) -> None:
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
    typer.echo(f"  saved in {CHECK_TABLE} and {path}")

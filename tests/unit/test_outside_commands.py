"""Test `run-outside`, `score-outside` and `show-outside` with fake LLMs and a fake box."""

import pandas as pd
import pytest
from fakes import TWO_CASES
from test_smolagents_agent import FINAL, FakeBox, step
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters import python_box
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.ports import ChatError

ONE_RUN = [step("final_answer(x)")]


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


@pytest.fixture
def ready(folder, monkeypatch):
    """Labels for both cases, and a box that always gives the same answer."""
    rows = [
        {"case": case, "label": label, "season": season, "fact": ""}
        for case in ("practice_001", "practice_002")
        for label, season in (("famous_wrong", "IPL 2023"), ("quiet_wrong", "IPL 2012"))
    ]
    pd.DataFrame(rows).to_csv(folder / "labels.csv", index=False)
    monkeypatch.setattr(python_box, "PythonBox", lambda path, seconds: FakeBox([FINAL]))
    return folder


def test_every_case_runs_with_every_label_and_only_once(ready, llms):
    llms(gemini=[ONE_RUN] * 6)
    result = run("run-outside", "--llm", "gemini")
    assert result.exit_code == 0, result.output
    assert "6 of 6 runs are finished" in result.output
    records = JsonlRunLog(ready / "runs/outside/practice/large.jsonl").read()
    assert [one["season_shown"] for one in records[:3]] == [None, "IPL 2023", "IPL 2012"]
    assert not (ready / "runs/practice").exists()
    again = run("run-outside", "--llm", "gemini")
    assert "6 of 6 runs are finished" in again.output
    assert len(JsonlRunLog(ready / "runs/outside/practice/large.jsonl").read()) == 6


def test_the_main_cases_are_locked(ready, llms):
    result = run("run-outside", "--llm", "gemini", "--cases", "main")
    assert result.exit_code == 1
    assert "the outside agent is not frozen" in result.output


def test_a_failed_run_is_repeated(ready, llms, monkeypatch):
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    llms(gemini=[[ChatError("lost")], *[ONE_RUN] * 3])
    result = run("run-outside", "--llm", "gemini", "--case", "practice_001")
    assert "Failed: lost" in result.output
    assert "3 of 3 runs are finished" in result.output


def test_the_local_llm_gets_more_room(ready, llms, monkeypatch):
    fakes = llms(local=[ONE_RUN] * 3)
    seen = []
    monkeypatch.setattr(cli, "OllamaChat", lambda settings: seen.append(settings) or fakes[0])
    assert run("run-outside", "--llm", "local", "--case", "practice_001").exit_code == 0
    assert seen[0].context_tokens == 32768
    assert seen[0].model == "qwen3.5:9b"


def test_score_and_show(ready, llms):
    assert run("score-outside").exit_code == 1
    assert run("show-outside", "practice_001").exit_code == 1
    llms(gemini=[ONE_RUN] * 3)
    run("run-outside", "--llm", "gemini", "--case", "practice_001")
    TWO_CASES.to_csv(ready / "cases/truth.csv", index=False)
    assert "smolagents" in run("score-outside").output
    assert "final_answer(x)" in run("show-outside", "practice_001").output

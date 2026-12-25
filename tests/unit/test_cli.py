"""Test `check-llm` from start to end, with fake LLMs and a temporary results folder."""

import csv
import json
from pathlib import Path

import pytest
from fakes import FakeChat, FakeTracker, call
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.settings import load_llm_settings
from whyfail.application.check_llm import make_call_tests
from whyfail.application.ports import ChatError

ROOT = Path(__file__).parents[2]


class PerfectChat(FakeChat):
    """Calls every function correctly, but knows nothing about cricket."""

    def __init__(self, name):
        check = load_llm_settings(ROOT / "configs/llms.yaml").check
        tests = make_call_tests(check.call_tests, check.seed)
        calls = [[call(step.function, **step.arguments) for step in t.steps] for t in tests]
        super().__init__([*calls, *[[call("answer", text="unknown")]] * 10])
        self.name = name

    def load(self):
        return 1.0


@pytest.fixture
def tracker(monkeypatch):
    fake = FakeTracker()
    monkeypatch.setattr(cli, "MlflowTracker", lambda database, files_folder: fake)
    return fake


@pytest.fixture
def run(tmp_path, monkeypatch, tracker):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(cli, "CHECK_TABLE", tmp_path / "llm_check.csv")
    monkeypatch.setattr(cli, "CHECK_DETAILS", tmp_path / "details")
    monkeypatch.setattr(cli, "read_gemini_key", lambda _: "fake-key")
    monkeypatch.setattr(cli, "OllamaChat", lambda settings: PerfectChat(settings.model))
    monkeypatch.setattr(cli, "GeminiLiveChat", lambda settings, key: PerfectChat("gemini-test"))
    return lambda *options: CliRunner().invoke(cli.app, ["check-llm", *options])


def test_both_llms_are_tested_and_saved(run, tmp_path):
    result = run("--model", "local:1b")
    assert result.exit_code == 0, result.output
    assert result.output.count("20 of 20 right") == 2
    assert result.output.count("0 of 10 right") == 2
    with (tmp_path / "llm_check.csv").open(encoding="utf-8") as file:
        assert [row["model"] for row in csv.DictReader(file)] == ["local:1b", "gemini-test"]
    details = json.loads((tmp_path / "details/local_1b.json").read_text(encoding="utf-8"))
    assert (len(details["calls"]), len(details["quiz"])) == (20, 10)


def test_every_llm_becomes_one_tracked_run(run, tracker, tmp_path):
    run("--model", "local:1b")
    assert [(r["experiment"], r["name"]) for r in tracker.runs] == [
        ("llm-check", "local:1b"),
        ("llm-check", "gemini-test"),
    ]
    local = tracker.runs[0]
    assert (local["settings"]["model"], local["settings"]["temperature"]) == ("local:1b", 0)
    assert (local["numbers"]["calls_passed"], local["numbers"]["quiz_right"]) == (20, 0)
    assert all(isinstance(value, int | float) for value in local["numbers"].values())
    assert local["files"] == [tmp_path / "details/local_1b.json"]
    assert "fake-key" not in str(tracker.runs)


def test_a_missing_key_gives_advice_and_not_a_crash(run, monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / "missing.env")
    result = CliRunner().invoke(cli.app, ["check-llm", "--llm", "gemini"])
    assert result.exit_code == 1
    assert "Put your Gemini key" in result.output


def test_ollama_problems_are_shown(run, monkeypatch):
    class Broken(PerfectChat):
        def load(self):
            raise ChatError("Ollama did not answer")

    monkeypatch.setattr(cli, "OllamaChat", lambda settings: Broken("x"))
    result = run("--llm", "local")
    assert result.exit_code == 1
    assert "Ollama did not answer" in result.output

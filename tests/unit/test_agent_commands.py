"""Test `run`, `show-run` and `score` from start to end, with fake LLMs and two small cases."""

import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fakes import FakeChat, call, make_case
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.ports import ChatError
from whyfail.domain.causes import Bug

CHECK = call("compare_periods", measure="runs_10")
SUBMIT = call(
    "submit_answer",
    **{"reason": "Runs are lost.", "cause": "data_broke", "faulty_part": "runs"},
    **{"action": "repair", "evidence": [1]},
)
INVESTIGATION = [CHECK, SUBMIT]
GUESS = [call("guess_season", season="IPL 2020")]
TRUTH = pd.DataFrame(
    {
        "case": ["practice_001", "practice_002"],
        "cause": ["data_broke", "game_changed"],
        "faulty_part": ["runs", "none"],
        "season": ["IPL 2020", "IPL 2021"],
        "clues": ["runs_10", "total"],
    }
)


class FakeLLM(FakeChat):
    def __init__(self, name, sessions):
        super().__init__(sessions)
        self.name = name
        self.loaded = False

    def load(self):
        self.loaded = True

    @property
    def alerts(self):
        """The first message of every session."""
        kinds = [kind for kind, _ in self.received]
        return [self.received[at + 1][1] for at, kind in enumerate(kinds) if kind == "start"]


@pytest.fixture
def folder(tmp_path, monkeypatch, write_config, results, tracker):
    """Two cases without a truth file, and the real texts for the agent."""
    config = yaml.safe_load(cli.CASE_CONFIG.read_text(encoding="utf-8"))
    config["cases"]["folder"] = str(tmp_path / "cases")
    write_config("CASE_CONFIG", config)
    cases = [make_case("practice_001", Bug.LOST_RUNS), make_case("practice_002")]
    CaseFiles(tmp_path / "cases").save([*cases, make_case("case_001")], TRUTH)
    (tmp_path / "cases/truth.csv").unlink()

    seasons = pd.DataFrame({"league": ["IPL", "BPL"], "season": [2020, 2021]})
    (tmp_path / "tables").mkdir()
    seasons.to_csv(tmp_path / "tables/season_averages.csv", index=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=not-a-real-key", encoding="utf-8")
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(cli, "RUN_LOGS", tmp_path / "runs")
    return tmp_path


@pytest.fixture
def llms(monkeypatch):
    """`llms(local=sessions, gemini=sessions)` puts fakes in the place of the real LLMs."""

    def prepare(local=(), gemini=()):
        fakes = FakeLLM("small:9b", local), FakeLLM("large", gemini)
        monkeypatch.setattr(cli, "OllamaChat", lambda settings: fakes[0])
        monkeypatch.setattr(cli, "GeminiLiveChat", lambda settings, key: fakes[1])
        return fakes

    return prepare


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


def test_both_llms_investigate_every_practice_case(folder, llms, tracker):
    local, gemini = llms(local=[INVESTIGATION, GUESS] * 2, gemini=[INVESTIGATION, GUESS] * 2)
    result = run("run", "--cases", "practice", "--agent", "normal")
    assert result.exit_code == 0, result.output
    assert local.loaded
    assert result.output.count("Answer: data_broke, faulty part: runs, action: repair") == 4

    records = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()
    assert [record["case"] for record in records] == ["practice_001", "practice_002"]
    assert [record["season_guess"] for record in records] == ["IPL 2020"] * 2
    assert len({record["setup"] for record in records}) == 1
    other = JsonlRunLog(folder / "runs/practice/large.jsonl").read()
    assert len(other) == 2
    assert other[0]["setup"] != records[0]["setup"]  # another LLM has other settings

    assert [run["experiment"] for run in tracker.runs] == ["agent-runs"] * 2
    assert tracker.runs[0]["name"] == "normal small:9b hidden"
    assert tracker.runs[0]["numbers"]["answered"] == 2
    assert "key" not in str(tracker.runs)


def test_one_case_with_a_chosen_season(folder, llms):
    local, _ = llms(local=[INVESTIGATION])
    result = run("run", "--llm", "local", "--case", "practice_002", "--season", "BPL 2021")
    assert result.exit_code == 0, result.output
    (alert,) = local.alerts  # there is no second session for a guess
    assert "The matches of period B are from BPL 2021." in alert
    (record,) = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()
    assert (record["label"], record["season_shown"]) == ("chosen", "BPL 2021")


def test_the_main_cases_are_closed_until_the_freeze(folder, llms):
    llms()
    assert run("run", "--cases", "case").exit_code == 2
    result = run("run", "--case", "case_001")
    assert result.exit_code == 1
    assert "there is no case_001 here. Use one of: practice_001, practice_002" in result.output


def test_without_cases_there_is_advice(folder, llms):
    llms()
    shutil.rmtree(folder / "cases")
    result = run("run")
    assert result.exit_code == 1
    assert "there are no cases yet. Build them with: uv run dvc repro" in result.output


@pytest.mark.parametrize("problem", [ChatError("Ollama is not running"), None])
def test_a_missing_llm_gives_a_message(folder, llms, monkeypatch, problem):
    local, _ = llms()
    if problem:
        monkeypatch.setattr(local, "load", lambda: (_ for _ in ()).throw(problem))
    else:
        (folder / ".env").write_text("GEMINI_API_KEY=put-your-key-here", encoding="utf-8")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = run("run")
    assert result.exit_code == 1
    assert "Stopped: " in result.output
    assert not (folder / "runs").exists()


def test_a_run_can_be_read_and_a_repeat_does_not_replace_it(folder, llms):
    assert run("show-run", "practice_001").exit_code == 1
    unsure = call("submit_answer", **{**SUBMIT.calls[0].arguments, "cause": "not_sure"})
    llms(local=[INVESTIGATION, GUESS, [CHECK, unsure], GUESS])
    for _ in range(2):
        assert run("run", "--llm", "local", "--case", "practice_001").exit_code == 0
    result = run("show-run", "practice_001")
    assert result.exit_code == 0
    assert "Check 1: compare_periods(measure=runs_10)" in result.output
    assert "Answer: data_broke" in result.output
    assert "not_sure" not in result.output


def test_saved_runs_are_compared_with_the_truth(folder, llms, tracker):
    llms(local=[INVESTIGATION, GUESS] * 2)
    assert run("run", "--llm", "local").exit_code == 0
    TRUTH.to_csv(folder / "cases/truth.csv", index=False)
    result = run("score")
    assert result.exit_code == 0, result.output
    scores = tracker.runs[-1]
    assert (scores["experiment"], scores["name"]) == ("agent-scores", "normal small:9b hidden")
    # The lost runs of the first case were found. In the second case, the game changed.
    expected = {"right_cause": 1, "right_data_question": 1, "right_game_question": 1, "runs": 2}
    assert expected.items() <= scores["numbers"].items()
    # The evidence of the first answer is a check of the runs, and this is where the clue is.
    assert scores["numbers"]["clue_in_evidence"] == 1


def test_repeated_runs_can_be_counted_too(folder, llms, tracker):
    unsure = call("submit_answer", **{**SUBMIT.calls[0].arguments, "cause": "not_sure"})
    llms(local=[INVESTIGATION, GUESS, [CHECK, unsure], GUESS])
    for _ in range(2):
        assert run("run", "--llm", "local", "--case", "practice_001").exit_code == 0
    TRUTH.to_csv(folder / "cases/truth.csv", index=False)
    assert run("score").exit_code == 0
    assert tracker.runs[-1]["numbers"]["runs"] == 1
    saved = len(tracker.runs)
    result = run("score", "--every-run")
    assert result.exit_code == 0
    assert "not_sure" in result.output
    assert "Repeated runs" in result.output
    assert len(tracker.runs) == saved  # only the real result goes to MLflow


def test_without_runs_there_is_nothing_to_score(folder):
    TRUTH.to_csv(folder / "cases/truth.csv", index=False)
    result = run("score")
    assert result.exit_code == 1
    assert "There are no runs yet" in result.output


def test_agent_code_and_prompts_do_not_know_the_truth():
    package = Path(cli.__file__).parent
    files = [
        *(package / "application").glob("agent_*.py"),
        package / "adapters/langgraph_agents.py",
        package / "application/run_experiment.py",
        Path("configs/agent.yaml"),
    ]
    assert len(files) == 6
    for file in files:
        code = file.read_text(encoding="utf-8").lower()
        assert "load_truth" not in code
        assert "truth.csv" not in code
        assert "right_action" not in code

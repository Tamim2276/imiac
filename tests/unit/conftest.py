"""Shared set-up for the command tests: config files and records in a temporary folder."""

import pandas as pd
import pytest
import yaml
from fakes import TWO_CASES, FakeLLM, FakeTracker, make_case

from whyfail import cli
from whyfail.adapters.case_files import CaseFiles
from whyfail.domain.causes import Bug


@pytest.fixture
def tracker(monkeypatch):
    fake = FakeTracker()
    monkeypatch.setattr(cli, "MlflowTracker", lambda database, files_folder: fake)
    return fake


@pytest.fixture
def write_config(tmp_path, monkeypatch):
    """`write_config("DATA_CONFIG", settings)` saves a file, and the commands read it."""

    def write(constant, settings):
        path = tmp_path / f"{constant.lower()}.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        monkeypatch.setattr(cli, constant, path)

    return write


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A temporary folder for tables and figures."""
    monkeypatch.setattr(cli, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(cli, "FIGURES", tmp_path / "figures")
    return tmp_path


@pytest.fixture
def data_config(tmp_path, write_config):
    """The clean tables are in a temporary folder. Returns this folder."""
    folder = tmp_path / "processed"
    write_config(
        "DATA_CONFIG",
        {
            "sources": {"IPL": {"file": "not-used.zip", "sha256": "0"}},
            "processed_folder": str(folder),
            "scorecard_link": "https://example.org/{match}",
            "teams": {"IPL": {"Reds": "New Reds"}},
            "venues": {"IPL": {}},
        },
    )
    return folder


@pytest.fixture
def folder(tmp_path, monkeypatch, write_config, results, tracker):
    """Two cases without a truth file, and the real texts for the agents."""
    config = yaml.safe_load(cli.CASE_CONFIG.read_text(encoding="utf-8"))
    config["cases"]["folder"] = str(tmp_path / "cases")
    write_config("CASE_CONFIG", config)
    cases = [make_case("practice_001", Bug.LOST_RUNS), make_case("practice_002")]
    CaseFiles(tmp_path / "cases").save([*cases, make_case("case_001")], TWO_CASES)
    (tmp_path / "cases/truth.csv").unlink()

    seasons = pd.DataFrame({"league": ["IPL", "BPL"], "season": [2020, 2021]})
    (tmp_path / "tables").mkdir()
    seasons.to_csv(tmp_path / "tables/season_averages.csv", index=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=not-a-real-key", encoding="utf-8")
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(cli, "RUN_LOGS", tmp_path / "runs")
    monkeypatch.setattr(cli, "LABELS", tmp_path / "labels.csv")
    return tmp_path


@pytest.fixture
def llms(monkeypatch):
    """`llms(local=sessions, gemini=sessions)` puts fakes in the place of the real LLMs."""

    def prepare(local=(), gemini=(), gemini_text=()):
        fakes = FakeLLM("small:9b", local), FakeLLM("large", gemini)
        text_model = FakeLLM("large-text", gemini_text)
        monkeypatch.setattr(cli, "OllamaChat", lambda settings: fakes[0])
        monkeypatch.setattr(cli, "GeminiLiveChat", lambda settings, key: fakes[1])
        monkeypatch.setattr(cli, "GeminiTextChat", lambda settings, key: text_model)
        return fakes

    return prepare

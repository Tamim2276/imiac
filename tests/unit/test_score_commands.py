"""Test `choose-model` and `drift-test` from start to end, with made-up matches."""

import numpy as np
import pandas as pd
import pytest
import yaml
from fakes import FakeTracker
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.parquet_store import ParquetStore

SEASONS = range(2010, 2019)
CONFIG = {
    "prior_matches": 5,
    "seed": 1,
    "lightgbm": {"num_leaves": 3, "n_estimators": 20},
    "choice": {
        "seasons": {"league": "IPL", "first_season": 2011, "test_seasons": [2013, 2014]},
        "lightgbm_values": {"num_leaves": [3], "n_estimators": [1, 20]},
        "shuffles": 2,
    },
    "drift": {
        "fresh_seasons": 2,
        "rule_change": 2017,
        "tests": [{"league": "IPL", "first_season": 2011, "old_until": 2014}],
    },
}


def make_innings():
    """40 matches in every season. From 2017 on, 40 more runs come after 10 overs."""
    rng = np.random.default_rng(3)
    season = np.repeat(SEASONS, 40)
    runs_10 = rng.integers(50, 100, len(season))
    late = np.where(season >= 2017, 120, 80) + rng.integers(-10, 11, len(season))
    teams = np.array(["Reds", "Blues", "Greens", "Golds"])
    start = pd.to_datetime([f"{year}-04-01" for year in season])
    return pd.DataFrame(
        {
            "league": "IPL",
            "season": season,
            "date": start + pd.to_timedelta(np.tile(range(40), len(SEASONS)), unit="D"),
            "venue": rng.choice(["Hill", "Lake"], len(season)),
            "batting_team": rng.choice(teams[:2], len(season)),
            "bowling_team": rng.choice(teams[2:], len(season)),
            "runs_10": runs_10,
            "wickets_10": rng.integers(0, 5, len(season)),
            "runs_6_to_10": runs_10 // 2,
            "total": runs_10 + late,
        }
    )


@pytest.fixture
def tracker(monkeypatch):
    fake = FakeTracker()
    monkeypatch.setattr(cli, "MlflowTracker", lambda database, files_folder: fake)
    return fake


@pytest.fixture
def config():
    """The settings. A test may change them."""
    return {**CONFIG}


@pytest.fixture
def run(tmp_path, monkeypatch, tracker, config):
    ParquetStore(tmp_path / "processed").save("innings", make_innings())
    data = {
        "sources": {},
        "processed_folder": str(tmp_path / "processed"),
        "scorecard_link": "",
        "teams": {},
        "venues": {},
    }
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(cli, "DATA_CONFIG", tmp_path / "data.yaml")
    monkeypatch.setattr(cli, "SCORE_MODEL_CONFIG", tmp_path / "score_model.yaml")
    monkeypatch.setattr(cli, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(cli, "FIGURES", tmp_path / "figures")

    def run_command(name):
        (tmp_path / "score_model.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return CliRunner().invoke(cli.app, [name])

    return run_command


def test_choose_model_compares_all_tries(run, tracker, tmp_path):
    result = run("choose-model")
    assert result.exit_code == 0, result.output
    assert "The best of 5 tries" in result.output
    assert "Warning" not in result.output
    table = pd.read_csv(tmp_path / "tables/model_settings.csv")
    assert len(table) == 5
    assert table["average_error"].is_monotonic_increasing
    assert table["model"].iloc[-1] == "always the average"
    importance = pd.read_csv(tmp_path / "tables/input_importance.csv")
    assert set(importance["model"]) == {"LightGBM", "linear"}
    assert [run["experiment"] for run in tracker.runs] == [
        *["model-settings"] * 5,
        *["input-importance"] * 2,
    ]


def test_a_config_without_the_best_settings_gives_a_warning(run, config):
    config["lightgbm"] = {"num_leaves": 3, "n_estimators": 1}
    assert "does not use the best LightGBM settings" in run("choose-model").output


def test_drift_test_finds_the_change(run, tracker, tmp_path):
    result = run("drift-test")
    assert result.exit_code == 0, result.output
    assert result.output.count("Direction clearly off: 2017, 2018") == 2
    table = pd.read_csv(tmp_path / "tables/drift.csv", dtype={"season": str})
    assert (
        table["season"].tolist()
        == [*["2015", "2016", "2017", "2018"], "2015-2016", "2017-2018"] * 2
    )
    assert [run["name"] for run in tracker.runs] == [
        "IPL LightGBM old 2014",
        "IPL LightGBM fresh 2014",
        "IPL linear old 2014",
        "IPL linear fresh 2014",
    ]
    assert [path.name for path in (tmp_path / "figures").iterdir()] == ["drift_ipl_2014.pdf"]


def test_the_same_numbers_give_the_same_figure_file(run, tmp_path):
    """DVC compares bytes. A date inside the file would look like a new result."""
    figure = tmp_path / "figures/drift_ipl_2014.pdf"
    run("drift-test")
    first = figure.read_bytes()
    run("drift-test")
    assert figure.read_bytes() == first
    assert b"CreationDate" not in first

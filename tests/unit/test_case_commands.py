"""Test `try-pairs` and `build-cases` from start to end, with made-up matches."""

from pathlib import Path

import pandas as pd
import pytest
from fakes import make_matches
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.parquet_store import ParquetStore
from whyfail.domain.causes import Bug

# 80 more runs came after 10 overs. In 2015 it is 95. In single matches there is luck.
SEASONS = {2011: 80, 2012: 80, 2013: 80, 2014: 80, 2015: 95}
MATCHES = make_matches(SEASONS, matches=60, luck=5)
SCORE_MODEL = {
    "prior_matches": 5,
    "seed": 1,
    "lightgbm": {"num_leaves": 7, "n_estimators": 100},
    "choice": {
        "seasons": {"league": "IPL", "first_season": 2011, "test_seasons": [2013]},
        "lightgbm_values": {},
        "shuffles": 1,
    },
    "drift": {"fresh_seasons": 2, "rule_change": 2015, "tests": []},
}


@pytest.fixture
def config(tmp_path):
    """The settings. A test may change them."""
    return {
        "seed": 1,
        "old_models": {"IPL": [2011, 2013]},
        "rule_tolerance": 0.01,
        "bugs": {
            "size_step": 0.02,
            "largest_size": {bug.value: 0.5 for bug in Bug},
            "closest": 1.5,
        },
        "pairs": [
            {"league": "IPL", "changed": 2015, "normal": 2014, "bug": "missing_balls"},
            {"league": "IPL", "changed": 2015, "normal": 2014, "bug": "lost_runs"},
        ],
        "cases": {
            "folder": str(tmp_path / "cases"),
            "normal_limit": 6,
            "rules": {"halves_before": 2, "bug_share": 0.5},
            "both": [
                {
                    "cause": "both",
                    "half": "IPL 2015 H2",
                    "bug": "repeated_balls",
                    "looks_like": "IPL 2014 H1",
                }
            ],
            "practice_sets": {
                "practice": {
                    "seed": 2,
                    "plans": [{"cause": "data_broke", "half": "IPL 2014 H2", "bug": "lost_runs"}],
                },
                "toy": {
                    "seed": 3,
                    "plans": [{"cause": "game_changed", "half": "IPL 2014 H2", "late_runs": 0.8}],
                },
            },
        },
    }


@pytest.fixture
def run(data_config, write_config, results, tracker, config):
    store = ParquetStore(data_config)
    store.save("innings", MATCHES.innings)
    store.save("balls", MATCHES.balls)
    write_config("SCORE_MODEL_CONFIG", SCORE_MODEL)

    def run_command(name):
        write_config("CASE_CONFIG", config)
        return CliRunner().invoke(cli.app, [name])

    return run_command


def test_try_pairs_shows_and_saves_every_pair(run, results, tracker):
    result = run("try-pairs")
    assert result.exit_code == 0, result.output
    assert "The fixed rules solve 1 of 2 pairs" in result.output
    table = pd.read_csv(results / "tables/pairs.csv")
    assert table["bug"].tolist() == ["missing_balls", "lost_runs"]
    assert (table["bug_direction"] - table["real_direction"]).abs().max() <= 1.5
    assert [run["experiment"] for run in tracker.runs] == ["lookalike-pairs"] * 2


def test_a_change_that_no_bug_can_copy_gives_a_message(run, config, results):
    config["bugs"]["largest_size"]["lost_runs"] = 0.02
    result = run("try-pairs")
    assert result.exit_code == 1
    assert "Stopped: lost_runs cannot copy a direction of -1" in result.output
    assert not (results / "tables").exists()


def test_build_cases_saves_the_cases_the_tables_and_one_run(run, config, results, tracker):
    result = run("build-cases")
    assert result.exit_code == 0, result.output
    assert "Half-seasons: 2 changed, 2 normal, 0 unclear" in result.output
    # We read this output too, so it does not show the answer of a single case.
    assert "case_0" not in result.output

    truth = CaseFiles(Path(config["cases"]["folder"])).load_truth()
    main = truth[truth["case"].str.startswith("case_")]
    assert main["cause"].value_counts().to_dict() == {"data_broke": 2, "game_changed": 2, "both": 1}
    assert truth["case"].tolist()[-2:] == ["practice_001", "toy_001"]

    summary = pd.read_csv(results / "tables/cases.csv")
    assert summary["cases"].sum() == len(main)
    rejected = pd.read_csv(results / "tables/rejected_cases.csv")
    assert set(rejected["bug"]) == {"repeated_balls", "repeated_wickets"}
    assert len(pd.read_csv(results / "tables/half_seasons.csv")) == 4
    assert [(run["experiment"], run["name"]) for run in tracker.runs] == [
        ("test-cases", "main cases")
    ]


def test_old_cases_are_not_overwritten(run, config, results):
    truth = Path(config["cases"]["folder"]) / "truth.csv"
    truth.parent.mkdir()
    truth.write_text("old", encoding="utf-8")
    result = run("build-cases")
    assert result.exit_code == 1
    assert "there are already cases" in result.output
    assert [path.name for path in truth.parent.iterdir()] == ["truth.csv"]
    assert truth.read_text(encoding="utf-8") == "old"


def test_an_impossible_practice_case_stops_everything(run, config, results):
    config["cases"]["practice_sets"]["practice"]["plans"][0]["bug"] = "repeated_balls"
    result = run("build-cases")
    assert result.exit_code == 1
    assert "impossible practice cases" in result.output
    assert not Path(config["cases"]["folder"]).exists()
    assert not (results / "tables").exists()

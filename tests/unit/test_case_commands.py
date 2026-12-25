"""Test `try-pairs` from start to end, with made-up matches."""

import pandas as pd
import pytest
from fakes import make_matches
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.parquet_store import ParquetStore

# 80 more runs came after 10 overs. In 2015 it is 95.
MATCHES = make_matches({2011: 80, 2012: 80, 2013: 80, 2014: 80, 2015: 95}, matches=40)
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
def config():
    """The settings. A test may change them."""
    return {
        "seed": 1,
        "old_models": {"IPL": [2011, 2013]},
        "rule_tolerance": 0.01,
        "bugs": {
            "size_step": 0.02,
            "largest_size": dict.fromkeys(["missing_balls", "lost_runs"], 0.5),
            "closest": 1.5,
        },
        "pairs": [
            {"league": "IPL", "changed": 2015, "normal": 2014, "bug": "missing_balls"},
            {"league": "IPL", "changed": 2015, "normal": 2014, "bug": "lost_runs"},
        ],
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

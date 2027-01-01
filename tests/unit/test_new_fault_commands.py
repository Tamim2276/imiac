"""Stage 2: its command for the cases, its own freeze, and runs with a hidden season only."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from fakes import call, make_case, make_matches
from test_case_commands import SCORE_MODEL, SEASONS
from test_smolagents_agent import FINAL, FakeBox, step
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters import python_box
from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.settings import load_freeze_settings, load_outside_agent_settings
from whyfail.domain.causes import Bug

REAL = Path("configs/new_faults")
ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
RUN = [
    [call("compare_periods", measure="runs_10"), call("submit_answer", **ANSWER, evidence=[1])],
    [call("guess_season", season="IPL 2020")],
]
OWN_RUN = ("run-all", "--cases", "new_faults", "--llm", "local")
OUTSIDE_RUN = ("run-outside", "--cases", "new_faults", "--llm", "gemini")


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


@pytest.fixture
def own(tmp_path, monkeypatch):
    """A temporary folder for the settings of stage 2. Returns a function to change them."""
    folder = tmp_path / "new_faults"
    folder.mkdir()
    monkeypatch.setattr(cli, "NEW_FAULTS", folder)
    faults = yaml.safe_load((REAL / "faults.yaml").read_text(encoding="utf-8"))

    def write(**changes):
        rules = faults["rules"] | changes
        settings = faults | {"folder": str(tmp_path / "fault_cases"), "rules": rules}
        (folder / "faults.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        return folder

    return write


@pytest.fixture
def stage_2(folder, write_config, own, monkeypatch):
    """One case with a new fault, and the lists of what is frozen."""
    settings = own()
    CaseFiles(folder / "fault_cases").save(
        [make_case("more_001", Bug.LOST_RUNS)], pd.DataFrame({"case": ["more_001"]})
    )
    plan = {"agents": ["normal"], "labels": ["hidden"], "llms": ["local", "gemini"]}
    lists = {"FREEZE_CONFIG": "old.txt", "OUTSIDE_FREEZE_CONFIG": "outside.txt"}
    for constant, name in lists.items():
        (folder / name).write_text("first", encoding="utf-8")
        write_config(constant, {"files": [str(folder / name)], "packages": []})
    (folder / "new.txt").write_text("first", encoding="utf-8")
    for name, content in (
        ("experiment", {"steps": [plan], "pauses": [0]}),
        ("freeze", {"files": [str(folder / "new.txt")], "packages": []}),
    ):
        (settings / f"{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")
    monkeypatch.setattr(python_box, "PythonBox", lambda path, seconds: FakeBox([FINAL]))
    return folder


def test_the_command_builds_cases_of_all_leagues(
    own, data_config, write_config, results, tracker, tmp_path, monkeypatch
):
    leagues = tmp_path / "new_leagues"
    leagues.mkdir()
    monkeypatch.setattr(cli, "NEW_LEAGUES", leagues)
    for store, league, years in ((data_config, "IPL", 0), (tmp_path / "more_data", "BBL", 1)):
        # A change of 10 runs: swapped runs can copy it also in these small toy data.
        seasons = {year + years: runs for year, runs in (SEASONS | {2015: 90}).items()}
        matches = make_matches(seasons, matches=40, luck=5)
        ParquetStore(store).save("innings", matches.innings.assign(league=league))
        ParquetStore(store).save("balls", matches.balls)
    write_config("SCORE_MODEL_CONFIG", SCORE_MODEL)
    cases = {
        "seed": 1,
        "old_models": {"IPL": [2011, 2013]},
        "rule_tolerance": 0.01,
        "bugs": {"size_step": 0.1, "largest_size": {}, "closest": 1.5},
        "pairs": [],
        "cases": {
            "folder": str(tmp_path / "cases"),
            "normal_limit": 6,
            "rules": {"halves_before": 2, "bug_share": 0.5},
            "both": [],
            "practice_sets": {},
        },
    }
    write_config("CASE_CONFIG", cases)
    data = {
        "sources": {"BBL": {"file": "not-used.zip", "sha256": "0"}},
        "processed_folder": str(tmp_path / "more_data"),
        "scorecard_link": "",
        "teams": {"BBL": {}},
        "venues": {"BBL": {}},
        "choice": {"left_out_seasons": {}, "left_out_matches": [], "season_is_year": ["BBL"]},
    }
    new_cases = cases | {"old_models": {"BBL": [2012, 2014]}}
    for name, content in (("data", data), ("cases", new_cases)):
        (leagues / f"{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")

    own(cases=4, size_step=0.02, closest=3.0)
    result = run("build-new-faults")
    assert result.exit_code == 0, result.output
    truth = CaseFiles(tmp_path / "fault_cases").load_truth()
    assert truth["case"].str.startswith("more_").all()
    assert set(truth["cause"]) == {"data_broke"}
    counts = pd.read_csv(results / "tables/new_faults/faults.csv")
    assert (len(counts), counts["cases"].sum()) == (18, len(truth))
    assert [one["name"] for one in tracker.runs] == ["new faults"]
    again = run("build-new-faults")
    assert again.exit_code == 1
    assert "there are already cases" in again.output


def test_the_runs_need_the_old_and_the_own_freeze(stage_2, llms):
    llms(local=RUN, gemini=[[step("final_answer(x)")]])
    assert "the main cases are locked" in run(*OWN_RUN).output
    assert "the main cases are locked" in run("freeze", "--cases", "new_faults").output
    assert run("freeze").exit_code == 0
    assert "freeze --cases new_faults" in run(*OWN_RUN).output
    assert run("freeze", "--cases", "new_faults").exit_code == 0
    assert "the outside agent is not frozen" in run(*OUTSIDE_RUN).output
    assert run("freeze-outside").exit_code == 0

    for command in (OWN_RUN, OUTSIDE_RUN):
        result = run(*command)
        assert result.exit_code == 0, result.output
        assert "1 of 1 runs are finished" in result.output
    for log in ("new_faults/small_9b", "outside/new_faults/large"):
        records = JsonlRunLog(stage_2 / f"runs/{log}.jsonl").read()
        assert [(one["case"], one["label"]) for one in records] == [("more_001", "hidden")]
    assert (stage_2 / "tables/new_faults/frozen_setup.json").exists()


@pytest.mark.parametrize("name", ["old.txt", "new.txt"])
def test_a_change_in_either_list_stops_the_runs(stage_2, llms, name):
    llms(local=RUN)
    run("freeze")
    run("freeze", "--cases", "new_faults")
    (stage_2 / name).write_text("second", encoding="utf-8")
    result = run(*OWN_RUN)
    assert result.exit_code == 1
    assert f"{name}: " in result.output


def test_the_real_plan_has_every_run_of_its_comparisons():
    plan = cli.load_experiment_settings(REAL / "experiment.yaml").steps
    outside = load_outside_agent_settings(cli.OUTSIDE_CONFIG)
    steps = [*plan, cli._outside_step(outside, cli.CaseSet.NEW_FAULTS)]
    planned = {(agent, label) for one in steps for agent in one.agents for label in one.labels}
    assert {label for _, label in planned} == {"hidden"}
    for one in cli.load_result_settings(REAL / "results.yaml").comparisons:
        for side in (one.before, one.after):
            assert {(side.agent, label) for label in side.labels} <= planned


def test_everything_in_the_freeze_list_exists():
    files = load_freeze_settings(REAL / "freeze.yaml").files
    assert {REAL / f"{name}.yaml" for name in ("faults", "experiment", "results")} == set(files)
    assert all(path.exists() for path in files)

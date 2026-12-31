"""Test the second test on new leagues: the choice of matches, its commands and its own freeze."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fakes import call, make_case, make_match, make_matches
from test_case_commands import SCORE_MODEL, SEASONS
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.settings import load_freeze_settings, load_outside_agent_settings
from whyfail.application.new_leagues import MatchChoice, choose_matches
from whyfail.application.prepare_data import DataError
from whyfail.domain.causes import Bug

CHOICE = MatchChoice({"BBL": ["2026/27"]}, ["odd"], ["PSL"])
ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
RUN = [
    [call("compare_periods", measure="runs_10"), call("submit_answer", **ANSWER, evidence=[1])],
    [call("guess_season", season="IPL 2020")],
]


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


def test_the_choice_of_matches():
    covid = {"league": "PSL", "season_name": "2020/21"}
    matches = [
        make_match("odd", league="BBL"),
        make_match("too new", league="BBL", season_name="2026/27"),
        make_match("normal", league="BBL"),
        make_match("autumn", **covid, date=date(2020, 11, 14)),
        make_match("spring", **covid, date=date(2021, 2, 20)),
    ]
    kept = choose_matches(matches, CHOICE)
    assert [(match.match, match.season_name) for match in kept] == [
        ("normal", "2020/21"),
        ("autumn", "2020"),
        ("spring", "2021"),
    ]


def test_a_wrong_name_in_the_choice_is_an_error():
    with pytest.raises(DataError, match="odd"):
        choose_matches([make_match(league="BBL", season_name="2026/27")], CHOICE)


@pytest.fixture
def own(tmp_path, monkeypatch):
    """A temporary folder for the settings of the second test. Returns a function to write one."""
    folder = tmp_path / "new_leagues"
    folder.mkdir()
    monkeypatch.setattr(cli, "NEW_LEAGUES", folder)
    monkeypatch.setattr(cli, "NEW_LABELS", tmp_path / "new_labels.csv")

    def write(name, settings):
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")

    return write


def new_data(tmp_path, **changes):
    choice = {"left_out_seasons": {}, "left_out_matches": [], "season_is_year": ["BBL"]}
    return {
        "sources": {"BBL": {"file": "not-used.zip", "sha256": "0"}},
        "processed_folder": str(tmp_path / "new_processed"),
        "scorecard_link": "",
        "teams": {"BBL": {}},
        "venues": {"BBL": {}},
        "choice": {**choice, **changes},
    }


def test_the_new_leagues_get_their_own_tables(own, results, monkeypatch, tmp_path):
    class FakeSource:
        def __init__(self, league, file, sha256):
            pass

        def read(self):
            return [make_match("a", league="BBL"), make_match("b", league="BBL")]

    monkeypatch.setattr(cli, "CricsheetSource", FakeSource)
    own("data", new_data(tmp_path, left_out_matches=["b"]))
    result = run("prepare-new-leagues")
    assert result.exit_code == 0, result.output
    assert "Saved 1 innings" in result.output
    assert (results / "tables/new_leagues/season_averages.csv").exists()
    assert not (results / "tables/season_averages.csv").exists()

    own("data", new_data(tmp_path, left_out_matches=["c"]))
    result = run("prepare-new-leagues")
    assert result.exit_code == 1
    assert "nothing to leave out: c" in result.output


def test_new_cases_use_only_matches_of_the_new_leagues(
    own, data_config, write_config, results, tracker, tmp_path
):
    for folder, league, years in ((data_config, "IPL", 0), (tmp_path / "new_processed", "BBL", 1)):
        seasons = {year + years: runs for year, runs in SEASONS.items()}
        matches = make_matches(seasons, matches=60, luck=5)
        ParquetStore(folder).save("innings", matches.innings.assign(league=league))
        ParquetStore(folder).save("balls", matches.balls)
    write_config("SCORE_MODEL_CONFIG", SCORE_MODEL)
    settings = {
        "seed": 1,
        "old_models": {"IPL": [2011, 2013]},
        "rule_tolerance": 0.01,
        "bugs": {"size_step": 0.02, "largest_size": dict.fromkeys(map(str, Bug), 0.5)}
        | {"closest": 1.5},
        "pairs": [],
        "cases": {
            "folder": str(tmp_path / "cases"),
            "normal_limit": 6,
            "rules": {"halves_before": 2, "bug_share": 0.5},
            "both": [],
            "practice_sets": {},
        },
    }
    write_config("CASE_CONFIG", settings)
    new_folder = tmp_path / "new_cases"
    new_cases = {**settings["cases"], "folder": str(new_folder)}
    own("cases", {**settings, "old_models": {"BBL": [2012, 2014]}, "cases": new_cases})
    own("data", new_data(tmp_path))

    result = run("build-new-cases")
    assert result.exit_code == 0, result.output
    truth = CaseFiles(new_folder).load_truth()
    assert truth["case"].str.startswith("new_").all()
    assert truth["half"].str.startswith("BBL").all()
    assert set(truth["cause"]) == {"data_broke", "game_changed"}
    assert not (tmp_path / "cases").exists()
    assert "ipl_cases" not in pd.read_csv(results / "tables/new_leagues/cases.csv")
    assert [run["name"] for run in tracker.runs] == ["new leagues"]
    again = run("build-new-cases")
    assert again.exit_code == 1
    assert "there are already cases" in again.output


@pytest.fixture
def second_test(folder, write_config, own):
    """One main case and one new case, and a list of what is frozen for each of them."""
    CaseFiles(folder / "more").save(
        [make_case("new_001", Bug.LOST_RUNS)], pd.DataFrame({"case": ["new_001"]})
    )
    settings = yaml.safe_load(cli.CASE_CONFIG.read_text(encoding="utf-8"))
    settings["cases"]["folder"] = str(folder / "more")
    own("cases", settings)
    step = {"agents": ["normal"], "labels": ["hidden"], "llms": ["local", "gemini"]}
    own("experiment", {"steps": [step], "pauses": [0]})
    for name in ("old.txt", "new.txt"):
        (folder / name).write_text("first", encoding="utf-8")
    write_config("FREEZE_CONFIG", {"files": [str(folder / "old.txt")], "packages": []})
    own("freeze", {"files": [str(folder / "new.txt")], "packages": []})
    cli.NEW_LABELS.write_text("case,label,season,fact\n", encoding="utf-8")
    return folder


NEW_RUN = ("run-all", "--cases", "new_leagues", "--llm", "local")


def test_the_new_cases_need_both_freezes(second_test, llms):
    llms(local=RUN)
    assert "the main cases are locked" in run(*NEW_RUN).output
    assert "the main cases are locked" in run("freeze", "--cases", "new_leagues").output
    assert run("freeze").exit_code == 0
    assert "freeze --cases new_leagues" in run(*NEW_RUN).output
    assert run("freeze", "--cases", "new_leagues").exit_code == 0

    saved = second_test / "tables/new_leagues/frozen_setup.json"
    assert json.loads(saved.read_text(encoding="utf-8"))["cases"]["new_leagues"] == 1
    result = run(*NEW_RUN)
    assert result.exit_code == 0, result.output
    records = JsonlRunLog(second_test / "runs/new_leagues/small_9b.jsonl").read()
    assert [record["case"] for record in records] == ["new_001"]
    assert not (second_test / "runs/main").exists()


@pytest.mark.parametrize("name", ["old.txt", "new.txt"])
def test_a_change_in_either_list_stops_the_new_runs(second_test, llms, name):
    llms(local=RUN)
    run("freeze")
    run("freeze", "--cases", "new_leagues")
    (second_test / name).write_text("second", encoding="utf-8")
    result = run(*NEW_RUN)
    assert result.exit_code == 1
    assert f"{name}: " in result.output


@pytest.fixture
def later_runs(second_test, write_config, own):
    """The plan of the later runs: one prompt. The ready-made agent has a list of its own, too."""
    (second_test / "outside.txt").write_text("first", encoding="utf-8")
    outside = {"files": [str(second_test / "outside.txt")], "packages": []}
    write_config("OUTSIDE_FREEZE_CONFIG", outside)
    step = {"agents": ["one_prompt"], "labels": ["hidden"], "llms": ["local", "gemini"]}
    own("later_experiment", {"steps": [step], "pauses": [0]})
    own("later_freeze", {"files": [str(second_test / "new.txt")], "packages": []})
    return second_test


LATER_RUN = (*NEW_RUN, "--later")
FREEZE_LATER = ("freeze-outside", "--cases", "new_leagues")


def _freeze_everything():
    for command in (
        ("freeze",),
        ("freeze", "--cases", "new_leagues"),
        ("freeze-outside",),
        FREEZE_LATER,
    ):
        result = run(*command)
        assert result.exit_code == 0, result.output


def test_the_later_runs_need_all_freezes_and_have_their_own_folder(later_runs, llms):
    llms(local=RUN)
    assert "locked" in run(*LATER_RUN).output
    run("freeze")
    run("freeze", "--cases", "new_leagues")
    assert "the outside agent is not frozen" in run(*FREEZE_LATER).output
    run("freeze-outside")
    for command in (LATER_RUN, ("run-outside", "--llm", "local", "--cases", "new_leagues")):
        assert "the plan of the later runs is not frozen" in run(*command).output
    assert run(*FREEZE_LATER).exit_code == 0
    assert "nothing may change" in run(*FREEZE_LATER).output

    result = run(*LATER_RUN)
    assert result.exit_code == 0, result.output
    records = JsonlRunLog(later_runs / "runs/new_leagues_later/small_9b.jsonl").read()
    assert [(one["case"], one["agent"]) for one in records] == [("new_001", "one_prompt")]
    assert not (later_runs / "runs/new_leagues").exists()


@pytest.mark.parametrize("name", ["old.txt", "new.txt", "outside.txt"])
def test_a_change_in_any_list_stops_the_later_runs(later_runs, llms, name):
    llms(local=RUN)
    _freeze_everything()
    (later_runs / name).write_text("second", encoding="utf-8")
    result = run(*LATER_RUN)
    assert result.exit_code == 1
    assert f"{name}: " in result.output


def test_only_the_second_test_has_later_runs(later_runs):
    result = run("run-all", "--llm", "local", "--cases", "main", "--later")
    assert result.exit_code == 1
    assert "there are no later runs for the main cases" in result.output


def test_the_real_later_plan_has_every_run_of_its_comparisons():
    folder = Path("configs/new_leagues")
    plans = [folder / "experiment.yaml", folder / "later_experiment.yaml"]
    steps = [step for plan in plans for step in cli.load_experiment_settings(plan).steps]
    steps.append(cli._outside_step(load_outside_agent_settings(cli.OUTSIDE_CONFIG)))
    planned = {(agent, label) for step in steps for agent in step.agents for label in step.labels}
    settings = cli.load_result_settings(folder / "later_results.yaml")
    for one in settings.comparisons:
        for runs in (one.before, one.after):
            assert {(runs.agent, label) for label in runs.labels} <= planned, one.name
    frozen = load_freeze_settings(folder / "later_freeze.yaml").files
    assert set(frozen) == {folder / "later_experiment.yaml", folder / "later_results.yaml"}

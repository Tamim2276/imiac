"""Test the commands of the ready-made agent with fake LLMs and a fake box."""

import pandas as pd
import pytest
from fakes import TWO_CASES, call
from test_smolagents_agent import FINAL, FakeBox, step
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters import python_box
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.adapters.settings import load_freeze_settings, load_outside_agent_settings
from whyfail.application.ports import ChatError

ONE_RUN = [step("final_answer(x)")]
ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
OWN_RUN = [  # of our own agent: the questions, and then the guess of the season
    [call("compare_periods", measure="runs_10"), call("submit_answer", **ANSWER, evidence=[1])],
    [call("guess_season", season="IPL 2020")],
]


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


@pytest.fixture
def freeze_lists(ready, write_config):
    """What is frozen for the main runs, and what is frozen for the ready-made agent."""
    for name, constant in (("own", "FREEZE_CONFIG"), ("outside", "OUTSIDE_FREEZE_CONFIG")):
        (ready / f"{name}.txt").write_text("first", encoding="utf-8")
        write_config(constant, {"files": [str(ready / f"{name}.txt")], "packages": []})
    labels = pd.read_csv(ready / "labels.csv")
    main = labels[labels["case"] == "practice_001"].assign(case="case_001")
    pd.concat([labels, main]).to_csv(ready / "labels.csv", index=False)
    return ready


MAIN_RUN = ("run-outside", "--llm", "gemini", "--cases", "main")


def test_the_main_cases_need_both_freezes(freeze_lists, llms):
    llms(gemini=[ONE_RUN] * 3)
    assert "the main cases are locked" in run(*MAIN_RUN).output
    assert "the main cases are locked" in run("freeze-outside").output
    assert run("freeze").exit_code == 0
    assert "the outside agent is not frozen" in run(*MAIN_RUN).output
    assert not (freeze_lists / "runs/outside").exists()

    assert run("freeze-outside").exit_code == 0
    assert "nothing may change" in run("freeze-outside").output
    result = run(*MAIN_RUN)
    assert result.exit_code == 0, result.output
    records = JsonlRunLog(freeze_lists / "runs/outside/main/large.jsonl").read()
    assert [one["case"] for one in records] == ["case_001"] * 3
    assert not (freeze_lists / "runs/main").exists()


@pytest.mark.parametrize("name", ["own.txt", "outside.txt"])
def test_a_change_in_either_list_stops_the_main_runs(freeze_lists, llms, name):
    llms(gemini=[ONE_RUN] * 3)
    run("freeze")
    run("freeze-outside")
    (freeze_lists / name).write_text("second", encoding="utf-8")
    result = run(*MAIN_RUN)
    assert result.exit_code == 1
    assert f"{name}: " in result.output


def test_every_frozen_file_exists_and_the_connection_is_in_the_list():
    files = load_freeze_settings(cli.OUTSIDE_FREEZE_CONFIG).files
    assert all(path.exists() for path in files)
    box = load_outside_agent_settings(cli.OUTSIDE_CONFIG).box.folder
    assert {box / name for name in cli.BOX_FILES} <= set(files)
    assert {cli.OUTSIDE_CONFIG, cli.OUTSIDE_RESULT_CONFIG} <= set(files)


def test_the_comparisons_fit_to_the_plans():
    """Every run of a comparison is planned, for our own agents and for the ready-made one."""
    steps = [
        *cli.load_experiment_settings(cli.EXPERIMENT_CONFIG).steps,
        cli._outside_step(load_outside_agent_settings(cli.OUTSIDE_CONFIG)),
    ]
    planned = {(agent, label) for step in steps for agent in step.agents for label in step.labels}
    settings = cli.load_result_settings(cli.OUTSIDE_RESULT_CONFIG)
    for one in settings.comparisons:
        for runs in (one.before, one.after):
            assert {(runs.agent, label) for label in runs.labels} <= planned, one.name
    main = cli.load_result_settings(cli.RESULT_CONFIG)
    assert (settings.seed, settings.samples, settings.moved_totals) == (
        *(main.seed, main.samples),
        main.moved_totals,
    )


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


def test_the_results_need_every_run(ready, llms, monkeypatch, write_config):
    """Two cases, both LLMs. The fake runs of our own agents come from `run-all`."""
    plan = [{"agents": ["normal"], "labels": ["hidden", "famous_wrong", "quiet_wrong"]}]
    plan[0]["llms"] = ["local", "gemini"]
    write_config("EXPERIMENT_CONFIG", {"steps": plan, "pauses": [0]})
    pair = {
        "before": {"agent": "smolagents", "labels": ["famous_wrong"]},
        "after": {"agent": "normal", "labels": ["famous_wrong"]},
    }
    comparisons = [{"name": "old against ready-made", **pair, "above": -200}]
    settings = {"seed": 1, "samples": 10, "moved_totals": [], "comparisons": comparisons}
    write_config("OUTSIDE_RESULT_CONFIG", settings)
    TWO_CASES.assign(half="IPL 2020 H1", b_direction=-5.0).to_csv(
        ready / "cases/truth.csv", index=False
    )
    names = cli.load_llm_settings(cli.LLM_CONFIG)
    fakes = llms(local=[*OWN_RUN * 6, *[ONE_RUN] * 6], gemini=[*OWN_RUN * 6, *[ONE_RUN] * 6])
    for fake, llm in zip(fakes, ("local", "gemini"), strict=True):
        fake.name = getattr(names, llm).model
        assert run("run-all", "--llm", llm).exit_code == 0
    missing = run("make-outside-results", "--cases", "practice")
    assert missing.exit_code == 1
    assert "6 runs of the outside agent" in missing.output

    for llm in ("local", "gemini"):
        assert run("run-outside", "--llm", llm).exit_code == 0
    result = run("make-outside-results", "--cases", "practice")
    assert result.exit_code == 0, result.output
    tables = ready / "tables/outside/practice"
    assert len(list(tables.glob("*.csv"))) == len(cli.OUTSIDE_TABLES)
    assert set(pd.read_csv(tables / "right_answers.csv")["agent"]) == {"normal", "smolagents"}
    compared = pd.read_csv(tables / "comparisons.csv")
    assert "old against ready-made" in set(compared["comparison"])
    assert not (ready / "tables/practice").exists()

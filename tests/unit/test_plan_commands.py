"""Test `make-labels`, `run-all` and `progress` with fake LLMs, two cases and a small plan."""

import pandas as pd
import pytest
from fakes import TWO_CASES, call
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.ports import ChatError

LABELS = {
    "famous": ["IPL 2023", "IPL 2024"],
    "quiet": ["IPL 2012", "IPL 2013"],
    "facts": {"IPL 2023": "A new rule came.", "IPL 2024": "Another rule came."},
}
PLAN = {
    "steps": [
        {"agents": ["normal"], "labels": ["hidden", "famous_wrong"], "llms": ["local", "gemini"]},
        {"agents": ["blind_first"], "labels": ["famous_wrong"], "llms": ["local"]},
    ],
    "pauses": [0],
}
ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
SUBMIT = call("submit_answer", **ANSWER, evidence=[1])
NORMAL = [call("compare_periods", measure="runs_10"), SUBMIT]
GUESS = [call("guess_season", season="IPL 2020")]
ONE_CASE = [NORMAL, GUESS, NORMAL]  # hidden with a guess, then the famous season
LOST = [ChatError("no reply")]


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


@pytest.fixture
def planned(folder, write_config):
    """The labels need the truth. The agents run without it."""
    write_config("LABEL_CONFIG", LABELS)
    write_config("EXPERIMENT_CONFIG", PLAN)
    truth = folder / "cases/truth.csv"
    TWO_CASES.to_csv(truth, index=False)
    result = run("make-labels")
    assert result.exit_code == 0, result.output
    truth.unlink()
    return folder


@pytest.fixture
def log(planned):
    return JsonlRunLog(planned / "runs/practice/small_9b.jsonl")


def test_the_labels_are_saved_in_a_table(planned):
    table = pd.read_csv(planned / "labels.csv", keep_default_na=False)
    assert list(table) == ["case", "label", "season", "fact"]
    assert len(table) == 2 * 4
    true = table[table["label"] == "true"].set_index("case")["season"]
    assert true.to_dict() == {"practice_001": "IPL 2020", "practice_002": "IPL 2021"}


def test_run_all_follows_the_plan(planned, llms, log, tracker):
    local, _ = llms(local=[*ONE_CASE, *ONE_CASE, [SUBMIT], [SUBMIT]])
    result = run("run-all", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "small:9b: 0 of 6 runs are finished" in result.output
    assert "6 of 6 runs are finished, about 0.0 hours left" in result.output
    done = [(one["case"][-1], one["agent"], one["label"]) for one in log.read()]
    assert done == [
        *(("1", "normal", "hidden"), ("1", "normal", "famous_wrong")),
        *(("2", "normal", "hidden"), ("2", "normal", "famous_wrong")),
        *(("1", "blind_first", "famous_wrong"), ("2", "blind_first", "famous_wrong")),
    ]
    famous = [one["season_shown"] for one in log.read() if one["label"] == "famous_wrong"]
    assert set(famous) == set(LABELS["famous"])
    assert sum("You already worked on this case" in alert for alert in local.alerts) == 2
    # One MLflow run for every agent and label
    names = [f"{one['name']} {one['numbers']['runs']}" for one in tracker.runs]
    assert names == [
        "normal small:9b hidden 2",
        "normal small:9b famous_wrong 2",
        "blind_first small:9b famous_wrong 2",
    ]


def test_a_second_start_goes_on_where_the_first_one_stopped(planned, llms, log):
    llms(local=[*ONE_CASE, LOST, LOST])
    stopped = run("run-all", "--llm", "local")
    assert stopped.exit_code == 1
    assert "Stopped: no reply. Start this command again later, to go on" in stopped.output
    assert "3 of 6" not in stopped.output

    llms(local=[*ONE_CASE, [SUBMIT], [SUBMIT]])
    result = run("run-all", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "small:9b: 2 of 6 runs are finished" in result.output
    finished = [one for one in log.read() if not one["error"]]
    assert len(finished) == 6
    assert len(log.read()) == 8  # the two lost ones are still there
    llms()
    assert "small:9b: 6 of 6 runs are finished" in run("run-all", "--llm", "local").output


def test_a_mistake_in_the_program_does_not_stop_the_other_runs(planned, llms, log):
    """The first reply is not a reply at all, so our own code breaks."""
    llms(local=[["nonsense"], NORMAL, GUESS, NORMAL, *ONE_CASE, [SUBMIT], [SUBMIT]])
    result = run("run-all", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "6 of 6 runs are finished" in result.output
    broken, *others = log.read()
    assert broken["error"].startswith("mistake in the program: AttributeError")
    assert (broken["case"], broken["agent"], broken["llm"]) == (
        *("practice_001", "normal"),
        "small:9b",
    )
    assert not any(one["error"] for one in others)


def test_a_problem_with_mlflow_does_not_stop_the_runs(planned, llms, log, tracker, monkeypatch):
    def broken(**_):
        raise OSError("database is locked")

    monkeypatch.setattr(tracker, "log_run", broken)
    llms(local=[*ONE_CASE, *ONE_CASE, [SUBMIT], [SUBMIT]])
    result = run("run-all", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert result.output.count("MLflow did not save this part: database is locked") == 3
    assert "6 of 6 runs are finished" in result.output


def test_blind_first_waits_for_the_normal_agent(planned, llms, log, write_config):
    """The first run of case 1 fails twice. So its blind-first run is not possible yet."""
    write_config("EXPERIMENT_CONFIG", {**PLAN, "pauses": [0, 0, 0]})
    llms(local=[LOST, LOST, NORMAL, *ONE_CASE, [SUBMIT]])
    result = run("run-all", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "4 of 6 runs are finished" in result.output
    blind = [one["case"] for one in log.read() if one["agent"] == "blind_first"]
    assert blind == ["practice_002"]
    llms(local=[NORMAL, GUESS, [SUBMIT]])
    assert "6 of 6 runs are finished" in run("run-all", "--llm", "local").output


def test_only_one_case(planned, llms, log):
    llms(local=[*ONE_CASE, [SUBMIT]])
    result = run("run-all", "--llm", "local", "--case", "practice_002")
    assert result.exit_code == 0, result.output
    assert {one["case"] for one in log.read()} == {"practice_002"}


def test_progress_needs_no_llm(planned, llms, log, monkeypatch):
    names = {"local": "small:9b", "gemini": "large"}
    settings = cli.load_llm_settings(cli.LLM_CONFIG)
    renamed = settings.model_copy(
        update={
            name: getattr(settings, name).model_copy(update={"model": model})
            for name, model in names.items()
        }
    )
    monkeypatch.setattr(cli, "load_llm_settings", lambda _: renamed)
    llms(local=[*ONE_CASE, LOST, LOST])
    run("run-all", "--llm", "local")
    result = run("progress")
    assert result.exit_code == 0, result.output
    small, large = result.output.split("large\n")
    assert "2 of 6 runs are finished, more than 0.0 hours left" in small  # no blind-first run yet
    assert "0 of 4 runs are finished, the first ones will show how long they take" in large
    assert "None" not in result.output


def test_without_labels_there_is_advice(planned, llms):
    (planned / "labels.csv").unlink()
    llms()
    for command in (["run-all", "--llm", "local"], ["progress"]):
        result = run(*command)
        assert result.exit_code == 1
        assert "there are no labels yet. Make them with: uv run dvc repro" in result.output

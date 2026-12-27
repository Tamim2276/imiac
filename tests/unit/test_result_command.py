"""Test `make-results` from start to end, with two cases and saved runs of fake LLMs."""

import pandas as pd
import pytest
from fakes import TWO_CASES
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.agent_questions import AgentKind
from whyfail.application.make_results import RunSet

PLAN = {
    "steps": [
        {"agents": ["normal"], "labels": ["hidden", "famous_wrong"], "llms": ["local", "gemini"]}
    ],
    "pauses": [0],
}
LABELS = {
    "famous": ["IPL 2023", "IPL 2024"],
    "quiet": ["IPL 2012", "IPL 2013"],
    "facts": {"IPL 2023": "A new rule came.", "IPL 2024": "Another rule came."},
}


@pytest.fixture
def logs(folder, write_config, monkeypatch):
    """All runs that the plan asks for. Every answer is "the data broke"."""
    write_config("EXPERIMENT_CONFIG", PLAN)
    truth = TWO_CASES.assign(half="IPL 2020 H1", b_direction=-5.0)
    truth.to_csv(folder / "cases/truth.csv", index=False)
    write_config("LABEL_CONFIG", LABELS)
    made = CliRunner().invoke(cli.app, ["make-labels"])
    assert made.exit_code == 0, made.output
    table = pd.read_csv(folder / "labels.csv")
    seasons = table.set_index(["case", "label"])["season"].to_dict()
    monkeypatch.setattr(cli, "_setups", lambda *_: dict.fromkeys(AgentKind, "abc"))
    logs = {}
    for name in ("local", "gemini"):
        model = getattr(cli.load_llm_settings(cli.LLM_CONFIG), name).model
        logs[name] = JsonlRunLog(folder / f"runs/practice/{cli.file_name(model)}.jsonl")
        for case in ("practice_001", "practice_002"):
            for label in ("hidden", "famous_wrong"):
                logs[name].add(make_record(case, model, label, seasons.get((case, label))))
    return logs


def make_record(case, llm, label, season):
    call = {"number": 1, "function": "compare_periods", "arguments": {"measure": "total"}}
    answer = {"cause": "data_broke", "faulty_part": "runs", "action": "repair", "evidence": [1]}
    costs = dict.fromkeys(("replies", "input_tokens", "output_tokens", "seconds"), 1)
    return {
        **{"setup": "abc", "case": case, "llm": llm, "agent": "normal", "label": label},
        **{"season_shown": season, "fact_shown": None, "calls": [call], "answer": answer},
        **{"season_guess": None, "error": "", **costs},
    }


def make_results(cases="practice"):
    return CliRunner().invoke(cli.app, ["make-results", "--cases", cases])


def test_all_tables_and_the_figure(logs, folder, tracker):
    result = make_results()
    assert result.exit_code == 0, result.output
    assert "Saved 9 tables" in result.output
    table = pd.read_csv(folder / "tables/practice/right_answers.csv")
    assert set(table["agent"]) == {"normal", "always_retrain", "fixed_rules", "cricket_laws"}
    figure = folder / "figures/practice/label_effect.pdf"
    first = figure.read_bytes()
    assert make_results().exit_code == 0
    assert figure.read_bytes() == first  # DVC compares bytes
    assert {run["experiment"] for run in tracker.runs} == {"results"}


def test_a_missing_run_stops_everything(logs, folder):
    """Nobody should see a part of the results."""
    (log,) = (folder / "runs/practice").glob("qwen*.jsonl")
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    result = make_results()
    assert result.exit_code == 1
    assert "Stopped: 1 runs of" in result.output
    assert not (folder / "tables/practice").exists()


def test_the_real_config_fits_to_the_plan():
    """Every run of a comparison is planned, for at least one LLM."""
    steps = cli.load_experiment_settings(cli.EXPERIMENT_CONFIG).steps
    planned = {(agent, label) for step in steps for agent in step.agents for label in step.labels}
    planned.add(("fixed_rules", "hidden"))
    settings = cli.load_result_settings(cli.RESULT_CONFIG)
    for one in settings.comparisons:
        for runs in (one.before, one.after):
            assert isinstance(runs, RunSet)
            assert {(runs.agent, label) for label in runs.labels} <= planned, one.name
    assert sum(bool(one.prediction) for one in settings.comparisons) == 4

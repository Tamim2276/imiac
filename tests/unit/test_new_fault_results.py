"""Stage 2, day 4: the tables for the new faults and for the real changes, with made-up runs."""

from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from test_result_command import make_record
from typer.testing import CliRunner

from whyfail import cli
from whyfail.application.new_fault_results import right_by_fault, right_on_real_changes
from whyfail.application.score_runs import score_runs

LLMS = ("small", "large")
OLD, OWN = ("split", "one_prompt", "normal"), ("split_own_checks", "one_prompt_own_checks")
NEW_FAULTS = pd.DataFrame(
    {
        "case": ["more_001", "more_002", "more_003"],
        "cause": "data_broke",
        "faulty_part": ["runs", "wickets", "wickets"],
        "also_right_part": [None, "number_of_balls", "runs"],
        "season": "BBL 2023",
        "clues": None,
        "half": ["BBL 2023 H1", "BBL 2023 H2", "BBL 2023 H2"],
        "bug": ["noisy_runs", "swapped_wickets", "swapped_wickets"],
        "b_direction": -5.0,
        "repair_works": True,
    }
)
CHANGES = pd.DataFrame(
    {
        "case": ["case_001", "case_002", "case_003"],
        "cause": ["game_changed", "game_changed", "data_broke"],
        "faulty_part": ["none", "none", "runs"],
        "season": "IPL 2024",
        "clues": "total",
    }
)


def record(case, agent, llm="small", cause="data_broke", label="hidden"):
    answer = {"cause": cause, "faulty_part": "runs", "action": "repair", "evidence": ["a_rule"]}
    return make_record(case, llm, label, None) | {"agent": agent, "answer": answer}


def test_every_fault_is_counted_for_each_way():
    """The third case also takes the answer `runs`, the second one only `number_of_balls`."""
    records = [record(case, "split") for case in NEW_FAULTS["case"]]
    table = right_by_fault(score_runs(records, NEW_FAULTS), NEW_FAULTS).set_index("bug")
    assert table["right_cause"].to_dict() == {"noisy_runs": 1, "swapped_wickets": 2}
    assert table["right_faulty_part"].to_dict() == {"noisy_runs": 1, "swapped_wickets": 1}
    assert table["runs"].to_dict() == {"noisy_runs": 1, "swapped_wickets": 2}


def test_real_changes_count_only_hidden_runs_of_the_chosen_cases():
    records = [
        record("case_001", "split", cause="game_changed"),
        record("case_002", "split", cause="both"),
        record("case_001", "split", cause="data_broke", label="famous_wrong"),
        record("case_003", "split"),
    ]
    table = right_on_real_changes([(records, CHANGES)], {"case_001", "case_002"})
    assert table[["right_cause", "sees_an_error", "runs"]].to_numpy().tolist() == [[1, 1, 2]]
    with pytest.raises(ValueError, match="the data is wrong too"):
        right_on_real_changes([(records, CHANGES)], {"case_001", "case_003"})


@pytest.fixture
def made_up(folder, monkeypatch):
    """All runs of both LLMs are there. Every way says that the data broke."""
    truths = {"new_faults": NEW_FAULTS, "main": CHANGES}

    def all_runs(agents, cases):
        names = truths[cases]["case"]
        return [record(case, one, llm) for case in names for one in agents for llm in LLMS]

    monkeypatch.setattr(cli, "_read_complete_runs", lambda cases, later=False: all_runs(OLD, cases))
    monkeypatch.setattr(
        cli, "_read_complete_outside_runs", lambda cases: all_runs(["smolagents"], cases)
    )
    monkeypatch.setattr(cli, "_read_complete_own_runs", lambda cases, _plan: all_runs(OWN, cases))
    monkeypatch.setattr(
        cli, "_case_files", lambda cases: SimpleNamespace(load_truth=lambda: truths[cases])
    )
    own = folder / "own"
    own.mkdir()
    plan = {"cases": {"new_faults": [], "main": ["case_001", "case_002"]}, "pauses": [0]}
    (own / "runs.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    real = cli.OWN_CHECKS_CONFIG.with_name("results.yaml").read_text(encoding="utf-8")
    (own / "results.yaml").write_text(real, encoding="utf-8")
    monkeypatch.setattr(cli, "OWN_CHECKS_CONFIG", own / "write.yaml")
    return folder


def test_the_command_saves_all_tables(made_up, tracker):
    result = CliRunner().invoke(cli.app, ["make-new-fault-results"])
    assert result.exit_code == 0, result.output
    folder = made_up / "tables/outside/new_faults"
    answers = pd.read_csv(folder / "right_answers.csv")
    assert set(answers["agent"]) == {*OLD, *OWN, "smolagents"}
    assert (answers["right_cause"] == 3).all()
    # The expectations of both files: 3 for the new faults, and 3 for the own checks.
    assert pd.read_csv(folder / "predictions.csv")["comparison"].nunique() == 6
    assert len(pd.read_csv(folder / "by_fault.csv")) == 2 * 6 * 2
    changes = pd.read_csv(folder / "real_changes.csv")
    assert set(changes["runs"]) == {2}
    assert changes["right_cause"].sum() == 0
    assert (changes["sees_an_error"] == 2).all()
    assert {one["experiment"] for one in tracker.runs} == {"results"}

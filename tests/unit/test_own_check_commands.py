"""Stage 2: the commands that let an LLM write its checks, run the agent with them, and count."""

import json

import pytest
import yaml
from fakes import TWO_CASES
from test_own_checks import ACTION, GUESS, game_report
from test_write_rules import INNINGS, FakeRunner, rule
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.ports import ChatError

GROUPS = ("one_value", "one_row", "several_rows")
SETTINGS = cli.load_own_check_settings(cli.OWN_CHECKS_CONFIG)
COLUMNS = " # " + " ".join(f"balls['{name}']" for name in SETTINGS.columns)
RULES = [
    rule(f"{group}_{number}", "0" + COLUMNS, group=group) for group in GROUPS for number in range(5)
]
PRACTICE = ("run-own", "--llm", "local")


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


@pytest.fixture
def own(folder, write_config, monkeypatch):
    """Ten old matches, two sessions, and a runner without a box."""
    config = yaml.safe_load(cli.OWN_CHECKS_CONFIG.read_text(encoding="utf-8"))
    write_config("OWN_CHECKS_CONFIG", config | {"sessions": 2})
    monkeypatch.setattr(cli, "RESULTS", folder)
    balls = INNINGS.assign(over=1)
    monkeypatch.setattr(cli, "_load_normal_matches", lambda settings: (INNINGS, balls))
    monkeypatch.setattr(cli, "_rule_runner", lambda settings: FakeRunner())
    return folder


def test_every_session_is_written_and_saved_only_once(own, llms, tracker):
    bad = rule("bad", "9" + COLUMNS, group="one_row")
    chat, _ = llms(local=[[bad, *RULES], RULES])
    result = run("write-checks", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "thrown one_row      bad: 90.0% break it" in result.output
    assert "Session 1 is finished: 15 of 16 rules stay" in result.output
    # The second session had the same rules, and they count once.
    assert "All sessions: 15 different rules stay" in result.output
    texts = [sent for kind, sent in chat.received if kind == "send"]
    assert len(set(texts)) == 2
    saved = json.loads((own / "own_checks/sessions/small_9b_1.json").read_text(encoding="utf-8"))
    assert [one["kept"] for one in saved["rules"]] == [False] + [True] * 15
    assert texts[0] == saved["settings"]["task"]
    assert [one["numbers"]["kept"] for one in tracker.runs] == [15, 15]
    again = run("write-checks", "--llm", "local")
    assert again.exit_code == 0, again.output
    assert "Session 2 was finished before" in again.output
    assert len(tracker.runs) == 2


def test_it_goes_on_after_a_problem(own, llms):
    llms(local=[RULES, [ChatError("no connection")]])
    result = run("write-checks", "--llm", "local")
    assert result.exit_code == 1
    assert "Stopped: no connection" in result.output
    llms(local=[RULES])
    result = run("write-checks", "--llm", "local")
    assert result.exit_code == 0, result.output
    assert "Session 1 was finished before" in result.output


def test_a_try_out_has_its_own_folder(own, llms):
    llms(local=[RULES, RULES])
    assert run("write-checks", "--llm", "local", "--try-out", "first").exit_code == 0
    assert len(list((own / "runs/own_checks_tries/first").glob("small_9b_*.json"))) == 2
    assert not (own / "own_checks").exists()


def test_the_agent_runs_with_the_saved_rules_and_is_counted(own, llms):
    llms()
    missing = run(*PRACTICE)
    assert missing.exit_code == 1
    assert "First: uv run whyfail write-checks" in missing.output

    sessions = [[game_report()], [ACTION], [GUESS]]
    llms(local=[RULES, RULES, *sessions, *sessions])
    run("write-checks", "--llm", "local")
    result = run(*PRACTICE)
    assert result.exit_code == 0, result.output
    assert "15 rules, 0 of 2 done" in result.output
    records = JsonlRunLog(own / "runs/own_checks/practice/small_9b.jsonl").read()
    assert [(one["case"], one["agent"], one["label"]) for one in records] == [
        ("practice_001", "split_own_checks", "hidden"),
        ("practice_002", "split_own_checks", "hidden"),
    ]
    assert "2 of 2 done" in run(*PRACTICE).output

    TWO_CASES.to_csv(own / "cases/truth.csv", index=False)
    table = run("score-own")
    assert table.exit_code == 0, table.output
    assert "split_own_checks" in table.output


def test_score_needs_runs_and_the_other_cases_are_locked(own, llms):
    assert "There are no runs yet" in run("score-own").output
    for cases in ("main", "new_leagues", "new_faults"):
        result = run(*PRACTICE, "--cases", cases)
        assert result.exit_code == 1
        assert "are locked until the freeze" in result.output

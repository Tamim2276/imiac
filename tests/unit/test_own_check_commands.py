"""Stage 2: the commands that let an LLM write its checks, run the agent with them, and count."""

import json
from pathlib import Path

import pytest
import typer
import yaml
from fakes import TWO_CASES, call
from test_own_checks import ACTION, GUESS, game_report
from test_write_rules import INNINGS, FakeRunner, rule
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.adapters.python_box import BoxReply
from whyfail.adapters.rule_runner import BoxRuleRunner
from whyfail.application.ports import ChatError
from whyfail.application.write_rules import Rule

GROUPS = ("one_value", "one_row", "several_rows")
SETTINGS = cli.load_own_check_settings(cli.OWN_CHECKS_CONFIG)
COLUMNS = " # " + " ".join(f"balls['{name}']" for name in SETTINGS.columns)
PROMPT = call(
    "submit_answer",
    reason="",
    cause="data_broke",
    faulty_part="runs",
    action="repair",
    evidence=[1],
)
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
    plan = cli.OWN_CHECKS_CONFIG.with_name("runs.yaml").read_text(encoding="utf-8")
    (folder / "runs.yaml").write_text(plan, encoding="utf-8")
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

    sessions = [[game_report()], [ACTION], [GUESS], [PROMPT], [GUESS]]
    llms(local=[RULES, RULES, *sessions, *sessions])
    run("write-checks", "--llm", "local")
    result = run(*PRACTICE)
    assert result.exit_code == 0, result.output
    assert "15 rules, 0 of 4 done" in result.output
    records = JsonlRunLog(own / "runs/own_checks/practice/small_9b.jsonl").read()
    assert [(one["case"], one["agent"], one["label"]) for one in records] == [
        ("practice_001", "split_own_checks", "hidden"),
        ("practice_001", "one_prompt_own_checks", "hidden"),
        ("practice_002", "split_own_checks", "hidden"),
        ("practice_002", "one_prompt_own_checks", "hidden"),
    ]
    assert "4 of 4 done" in run(*PRACTICE).output

    TWO_CASES.to_csv(own / "cases/truth.csv", index=False)
    table = run("score-own")
    assert table.exit_code == 0, table.output
    assert "split_own_checks" in table.output
    assert "one_prompt_own_checks" in table.output


def test_score_needs_runs_and_never_opens_the_real_cases(own, llms):
    assert "There are no runs yet" in run("score-own").output
    result = run("score-own", "--cases", "new_faults")
    assert result.exit_code == 1
    assert "stay closed until day 4" in result.output


# The real cases


@pytest.fixture
def locked(own, llms, monkeypatch, write_config):
    """Case_001 is in the plan, and all setups before this one are frozen."""
    monkeypatch.setattr(cli, "_require_all_others_frozen", lambda llm: None)
    files = ("write", "runs", "results")
    (own / "own").mkdir()
    for name in files:
        (own / f"own/{name}.yaml").write_text("{}", encoding="utf-8")
    config = yaml.safe_load(cli.OWN_CHECKS_CONFIG.read_text(encoding="utf-8"))
    plan = {"cases": {"main": ["case_001"]}, "pauses": [0]}
    lists = {"files": [str(own / "own/results.yaml")], "packages": []}
    for name, content in (("write", config), ("runs", plan), ("freeze", lists)):
        (own / f"own/{name}.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")
    monkeypatch.setattr(cli, "OWN_CHECKS_CONFIG", own / "own/write.yaml")
    models = yaml.safe_load(cli.LLM_CONFIG.read_text(encoding="utf-8"))
    models["local"]["model"], models["gemini"]["model"] = "small:9b", "large"
    write_config("LLM_CONFIG", models)
    llms(local=[RULES, RULES], gemini=[RULES, RULES])
    return own


def test_the_freeze_needs_the_checks_of_both_llms(locked):
    assert run("write-checks", "--llm", "gemini").exit_code == 0
    result = run("freeze-own")
    assert result.exit_code == 1
    assert "small_9b_1.json is not there" in result.output
    assert run("write-checks", "--llm", "local").exit_code == 0
    assert run("freeze-own").exit_code == 0
    assert "is there already" in run("freeze-own").output


def test_the_real_cases_run_after_the_freeze_and_show_no_answer(locked, llms):
    run("write-checks", "--llm", "both")
    real = (*PRACTICE, "--cases", "main")
    llms(local=[[game_report()], [ACTION], [GUESS], [PROMPT], [GUESS]])
    assert "locked until the freeze (uv run whyfail freeze-own)" in run(*real).output
    assert run("freeze-own").exit_code == 0
    result = run(*real)
    assert result.exit_code == 0, result.output
    assert "case_001  split_own_checks  saved" in result.output
    assert "data_broke" not in result.output
    assert "game_changed" not in result.output
    records = JsonlRunLog(locked / "runs/own_checks/main/small_9b.jsonl").read()
    assert [one["agent"] for one in records] == ["split_own_checks", "one_prompt_own_checks"]


@pytest.mark.parametrize("changed", ["own/results.yaml", "own_checks/sessions/large_2.json"])
def test_a_change_after_the_freeze_stops_the_runs(locked, changed):
    run("write-checks", "--llm", "both")
    run("freeze-own")
    (locked / changed).write_text("{}\n", encoding="utf-8")
    result = run(*PRACTICE, "--cases", "main")
    assert result.exit_code == 1
    assert "not the frozen setup any more" in result.output


def test_other_cases_and_try_outs_are_not_in_the_plan(locked):
    for more in (("--cases", "new_faults"), ("--cases", "main", "--rules", "somewhere")):
        result = run(*PRACTICE, *more)
        assert result.exit_code == 1
        assert "this is not in the plan" in result.output


def test_the_real_plan_has_the_new_faults_and_all_real_changes():
    """The list of cases is in the config, so the agents never need the file with the truth."""
    plan = cli.load_own_run_settings(Path("configs/own_checks/runs.yaml"))
    assert plan.cases["new_faults"] == []
    assert [len(plan.cases[name]) for name in ("main", "new_leagues")] == [10, 8]


def test_every_comparison_has_its_runs_and_the_freeze_has_every_file():
    folder = Path("configs/own_checks")
    agents = {"split_own_checks", "one_prompt_own_checks", "split", "one_prompt", "smolagents"}
    for one in cli.load_result_settings(folder / "results.yaml").comparisons:
        for side in (one.before, one.after):
            assert side.agent in agents
            assert side.labels == ("hidden",)
    files = cli.load_freeze_settings(folder / "freeze.yaml").files
    assert {folder / f"{name}.yaml" for name in ("write", "runs", "results")} <= set(files)
    assert all(path.exists() for path in files)


def test_the_counts_of_the_last_case_are_kept():
    """Two agents look at the same case, so the box opens only once for both."""
    opened = []

    class Box:
        def open(self, tables):
            opened.append(len(tables["innings"]))

        def run(self, code):
            return BoxReply(output=[1.0] * opened[-1], final=True)

        def close(self):
            pass

    runner = BoxRuleRunner(Box)
    rules = [Rule("a", "", "", "", "code")]
    first = runner.count(rules, INNINGS, INNINGS)
    assert runner.count(list(rules), INNINGS.copy(), INNINGS.copy()) is first
    assert opened == [10]
    assert len(runner.count(rules, INNINGS.head(5), INNINGS).table) == 5
    assert runner.count([], INNINGS, INNINGS).table.empty
    assert opened == [10, 5, 10]


def test_the_results_need_every_real_run(locked, llms):
    run("write-checks", "--llm", "both")
    plan = cli.load_own_run_settings(locked / "own/runs.yaml")
    with pytest.raises(typer.Exit):
        cli._read_complete_own_runs(cli.CaseSet.MAIN, plan)
    sessions = [[game_report()], [ACTION], [GUESS], [PROMPT], [GUESS]]
    llms(local=sessions, gemini=sessions)
    run("freeze-own")
    assert run("run-own", "--llm", "both", "--cases", "main").exit_code == 0
    records = cli._read_complete_own_runs(cli.CaseSet.MAIN, plan)
    assert [(one["llm"], one["agent"]) for one in records] == [
        (llm, agent)
        for llm in ("small:9b", "large")
        for agent in ("split_own_checks", "one_prompt_own_checks")
    ]

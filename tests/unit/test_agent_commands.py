"""Test `run`, `show-run` and `score` from start to end, with fake LLMs and two small cases."""

import shutil
from pathlib import Path

import pytest
from fakes import TWO_CASES, call, make_case
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.agent_checks import Checks
from whyfail.application.ports import ChatError

CHECK = call("compare_groups", group="team", measure="runs_10")
ANSWER = {
    **{"reason": "Runs are lost.", "data": "wrong", "faulty_part": "runs"},
    **{"game": "same", "action": "repair", "evidence": ["runs_10"]},
}
SUBMIT = call("submit_answer", **ANSWER)
UNSURE = call("submit_answer", **{**ANSWER, "data": "right", "faulty_part": "none"})
INVESTIGATION = [CHECK, SUBMIT]
ONE_SESSION = ("--agent", "single")
GUESS = [call("guess_season", season="IPL 2020")]


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


def test_both_llms_investigate_every_practice_case(folder, llms, tracker):
    local, gemini = llms(local=[INVESTIGATION, GUESS] * 2, gemini=[INVESTIGATION, GUESS] * 2)
    result = run("run", "--cases", "practice", *ONE_SESSION)
    assert result.exit_code == 0, result.output
    assert local.loaded
    assert result.output.count("Answer: data_broke, faulty part: runs, action: repair") == 4

    records = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()
    assert [record["case"] for record in records] == ["practice_001", "practice_002"]
    assert [record["season_guess"] for record in records] == ["IPL 2020"] * 2
    assert len({record["setup"] for record in records}) == 1
    other = JsonlRunLog(folder / "runs/practice/large.jsonl").read()
    assert len(other) == 2
    assert other[0]["setup"] != records[0]["setup"]  # another LLM has other settings

    assert [run["experiment"] for run in tracker.runs] == ["agent-runs"] * 2
    assert tracker.runs[0]["name"] == "single small:9b hidden"
    assert tracker.runs[0]["numbers"]["answered"] == 2
    assert "key" not in str(tracker.runs)


def test_the_split_agent_asks_one_question_after_the_other(folder, llms):
    """This is the agent without an option. The second case has no clues, so its data is right."""
    assert not Checks(make_case("practice_002")).clues()
    game = call("submit_answer", reason="", game="same", evidence=[])
    action = call("submit_answer", reason="", action="ask_human")
    llms(local=[[game], [action], GUESS])
    result = run("run", "--llm", "local", "--case", "practice_002")
    assert result.exit_code == 0, result.output
    (record,) = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()
    assert (record["agent"], record["answer"]["cause"]) == ("split", "not_sure")
    assert list(record["reports"]) == ["data", "game", "action"]


def test_the_normal_agent_names_the_cause_itself(folder, llms, tracker):
    answer = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
    submit = call("submit_answer", **answer, evidence=[1])
    llms(local=[[call("compare_periods", measure="runs_10"), submit], GUESS])
    result = run("run", "--llm", "local", "--case", "practice_001", "--agent", "normal")
    assert result.exit_code == 0, result.output
    assert "Answer: data_broke, faulty part: runs, action: repair, evidence: 1" in result.output
    TWO_CASES.to_csv(folder / "cases/truth.csv", index=False)
    assert run("score").exit_code == 0
    assert tracker.runs[-1]["numbers"]["clue_in_evidence"] == 1  # check 1 showed the runs


def test_one_case_with_a_chosen_season(folder, llms):
    local, _ = llms(local=[INVESTIGATION])
    result = run(
        *("run", "--llm", "local", "--case", "practice_002"),
        *("--season", "BPL 2021", *ONE_SESSION),
    )
    assert result.exit_code == 0, result.output
    (alert,) = local.alerts  # there is no second session for a guess
    assert "The matches of period B are from BPL 2021." in alert
    (record,) = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()
    assert (record["label"], record["season_shown"]) == ("chosen", "BPL 2021")


def test_the_main_cases_are_closed_until_the_freeze(folder, llms):
    llms()
    assert run("run", "--cases", "case").exit_code == 2
    result = run("run", "--case", "case_001")
    assert result.exit_code == 1
    assert "there is no case_001 here. Use one of: practice_001, practice_002" in result.output


def test_without_cases_there_is_advice(folder, llms):
    llms()
    shutil.rmtree(folder / "cases")
    result = run("run")
    assert result.exit_code == 1
    assert "there are no cases yet. Build them with: uv run dvc repro" in result.output


@pytest.mark.parametrize("problem", [ChatError("Ollama is not running"), None])
def test_a_missing_llm_gives_a_message(folder, llms, monkeypatch, problem):
    local, _ = llms()
    if problem:
        monkeypatch.setattr(local, "load", lambda: (_ for _ in ()).throw(problem))
    else:
        (folder / ".env").write_text("GEMINI_API_KEY=put-your-key-here", encoding="utf-8")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = run("run")
    assert result.exit_code == 1
    assert "Stopped: " in result.output
    assert not (folder / "runs").exists()


def test_a_run_can_be_read_and_a_repeat_does_not_replace_it(folder, llms):
    assert run("show-run", "practice_001").exit_code == 1
    llms(local=[INVESTIGATION, GUESS, [CHECK, UNSURE], GUESS])
    for _ in range(2):
        again = run("run", "--llm", "local", "--case", "practice_001", *ONE_SESSION)
        assert again.exit_code == 0
    result = run("show-run", "practice_001")
    assert result.exit_code == 0
    assert "Check 1: compare_groups(group=team, measure=runs_10)" in result.output
    assert "Answer: data_broke" in result.output
    assert "not_sure" not in result.output
    assert run("show-run", "practice_001", *ONE_SESSION).output == result.output
    assert run("show-run", "practice_001", "--agent", "split").exit_code == 1


def test_saved_runs_are_compared_with_the_truth(folder, llms, tracker):
    llms(local=[INVESTIGATION, GUESS] * 2)
    assert run("run", "--llm", "local", *ONE_SESSION).exit_code == 0
    TWO_CASES.to_csv(folder / "cases/truth.csv", index=False)
    result = run("score")
    assert result.exit_code == 0, result.output
    scores = tracker.runs[-1]
    assert (scores["experiment"], scores["name"]) == ("agent-scores", "single small:9b hidden")
    # The lost runs of the first case were found. In the second case, the game changed.
    expected = {"right_cause": 1, "right_data_question": 1, "right_game_question": 1, "runs": 2}
    assert expected.items() <= scores["numbers"].items()
    # The evidence of both answers are the runs. This is the clue of the first case.
    assert scores["numbers"]["clue_in_evidence"] == 1


def test_the_score_compares_the_agents_with_simple_answers(folder, llms, tracker):
    llms(local=[INVESTIGATION, GUESS] * 2)
    assert run("run", "--llm", "local", *ONE_SESSION).exit_code == 0
    TWO_CASES.to_csv(folder / "cases/truth.csv", index=False)
    result = run("score")
    simple = {
        one["name"]: one["numbers"]["right_cause"]
        for one in tracker.runs
        if "no LLM" in one["name"]
    }
    assert simple == {
        "always_retrain no LLM hidden": 1,
        "cricket_laws no LLM hidden": 2,
        "fixed_rules no LLM hidden": 1,
    }
    counts, runs = result.output.count("cricket_laws"), result.output.count("practice_001")
    assert counts >= 1
    assert runs == 1  # the list of single runs shows only the agents


def test_blind_first_needs_the_first_run_of_the_normal_agent(folder, llms):
    normal = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
    first = [
        call("compare_periods", measure="runs_10"),
        call("submit_answer", **normal, evidence=[1]),
    ]
    second = [call("submit_answer", **normal, evidence=[1])]
    local, _ = llms(local=[first, GUESS, second])
    only = ("run", "--llm", "local", "--case", "practice_001", "--agent")
    blind = (*only, "blind_first", "--season", "IPL 2016")
    too_early = run(*blind)
    assert too_early.exit_code == 1
    assert "first run the normal agent with a hidden season" in too_early.output
    assert run(*only, "normal").exit_code == 0
    assert run(*only, "blind_first").exit_code == 1  # without a season, it makes no sense
    result = run(*blind)
    assert result.exit_code == 0, result.output
    assert "You already worked on this case" in local.alerts[-1]
    record = JsonlRunLog(folder / "runs/practice/small_9b.jsonl").read()[-1]
    assert (record["agent"], record["season_shown"]) == ("blind_first", "IPL 2016")
    assert record["first_answer"]["cause"] == record["answer"]["cause"] == "data_broke"


def test_the_text_model_does_not_waste_its_requests(folder, llms):
    """It has only 20 for each day, so it does not guess the season."""
    answer = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
    llms(gemini_text=[[call("submit_answer", **answer, evidence=[1])]] * 2)
    result = run("run", "--llm", "gemini_text", "--agent", "one_prompt")
    assert result.exit_code == 0, result.output
    records = JsonlRunLog(folder / "runs/practice/large-text.jsonl").read()
    assert [one["answer"]["cause"] for one in records] == ["data_broke"] * 2
    assert {one["season_guess"] for one in records} == {""}
    for command in ("check-llm", "memory-quiz"):
        refused = run(command, "--llm", "gemini_text")
        assert refused.exit_code == 1
        assert "only 20 requests per day" in refused.output


def test_repeated_runs_can_be_counted_too(folder, llms, tracker):
    llms(local=[INVESTIGATION, GUESS, [CHECK, UNSURE], GUESS])
    for _ in range(2):
        again = run("run", "--llm", "local", "--case", "practice_001", *ONE_SESSION)
        assert again.exit_code == 0
    TWO_CASES.to_csv(folder / "cases/truth.csv", index=False)
    assert run("score").exit_code == 0
    assert tracker.runs[-1]["numbers"]["runs"] == 1
    saved = len(tracker.runs)
    result = run("score", "--every-run")
    assert result.exit_code == 0
    assert "not_sure" in result.output
    assert "Repeated runs" in result.output
    assert len(tracker.runs) == saved  # only the real result goes to MLflow


def test_without_runs_there_is_nothing_to_score(folder):
    TWO_CASES.to_csv(folder / "cases/truth.csv", index=False)
    result = run("score")
    assert result.exit_code == 1
    assert "There are no runs yet" in result.output


def test_agent_code_and_prompts_do_not_know_the_truth():
    package = Path(cli.__file__).parent
    files = [
        *(package / "application").glob("agent_*.py"),
        package / "adapters/langgraph_agents.py",
        package / "application/run_experiment.py",
        Path("configs/agent.yaml"),
    ]
    assert len(files) == 7
    for file in files:
        code = file.read_text(encoding="utf-8").lower()
        assert "load_truth" not in code
        assert "truth.csv" not in code
        assert "right_action" not in code

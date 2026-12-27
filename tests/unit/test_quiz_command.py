"""Test `memory-quiz` from start to end, with fake LLMs and a temporary results folder."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from fakes import FakeChat, call
from typer.testing import CliRunner

from whyfail import cli
from whyfail.application.ports import ChatError

QUIZ = {
    "rounds": {"local": 1, "gemini": 2},
    "rules": {"llm": "large", "league": "IPL", "count": 1, "known": 1, "same": 5},
    "questions": {"champion": "Who won {season}, {ended}?", "average_total": "Total {season}?"},
    "within": 5,
    "special": "Special {season}?",
    "change": "Change {season}?",
    "direction": "Direction {season}?",
    "reason": "Reason {season}?",
    "accepted": {"Reds": ["reds"], "Blues": ["blues"]},
    "seasons": {
        name: {
            **{"ended": "May", "champion": "Reds", "runner_up": "Blues", "most_runs": "Blues"},
            **{"most_wickets": ["Blues"], "average_total": total},
        }
        for name, total in (("IPL 2008", 160.0), ("IPL 2009", 180.0), ("BPL 2009", 150.0))
    },
}


class Expert(FakeChat):
    """Knows everything, and believes that the totals of 2009 rose by 20 runs."""

    def __init__(self, name):
        super().__init__([[]])
        self.name = name

    def load(self):
        return 1.0

    def start(self, system, functions):
        assert "memory" in system

    def send(self, message):
        answers = {
            **{"Who": "Reds", "Total": "160", "Special": "Nothing."},
            **{"Change": "20", "Direction": "higher", "Reason": "A new rule."},
        }
        return call("answer", text=answers[message.split()[0]])


@pytest.fixture
def run(monkeypatch, write_config, results, tracker):
    write_config("QUIZ_CONFIG", QUIZ)
    monkeypatch.setattr(cli, "read_gemini_key", lambda _: "fake-key")
    monkeypatch.setattr(cli, "OllamaChat", lambda settings: Expert("small"))
    monkeypatch.setattr(cli, "GeminiLiveChat", lambda settings, key: Expert("large"))
    return lambda *options: CliRunner().invoke(cli.app, ["memory-quiz", *options])


def test_both_llms_answer_and_the_seasons_are_chosen(run, results, tracker):
    result = run()
    assert result.exit_code == 0, result.output
    table = pd.read_csv(results / "tables/memory_quiz.csv")
    asked = 3 * 3 + 3  # three questions for every season, and three more for IPL 2009
    assert table.groupby("llm").size().to_dict() == {"small": asked, "large": 2 * asked}
    right = table[table["counts"]].groupby("question")["right"].mean()
    assert right["champion"] == 1
    assert right["average_total"] == pytest.approx(1 / 3)
    assert "famous: ['IPL 2009']" in result.output
    assert [run["name"] for run in tracker.runs] == ["small", "large"]
    assert tracker.runs[1]["settings"] == {"rounds": 2, "seasons": 3}
    assert tracker.runs[0]["numbers"]["right_ipl"] == 0.75
    assert "fake-key" not in str(tracker.runs)


def test_a_second_quiz_replaces_only_the_answers_of_this_llm(run, results):
    run()
    before = pd.read_csv(results / "tables/memory_quiz.csv")
    assert run("--llm", "local").exit_code == 0
    after = pd.read_csv(results / "tables/memory_quiz.csv")
    pd.testing.assert_frame_equal(before, after)


def test_a_missing_llm_gives_a_message(run, monkeypatch, results):
    class Broken(Expert):
        def load(self):
            raise ChatError("Ollama did not answer")

    monkeypatch.setattr(cli, "OllamaChat", lambda settings: Broken("small"))
    result = run()
    assert result.exit_code == 1
    assert "Stopped: Ollama did not answer" in result.output
    assert not (results / "tables").exists()


def test_the_quiz_of_the_study_does_not_know_the_truth():
    """It has nothing to do with the test cases."""
    assert "case" not in Path("configs/memory_quiz.yaml").read_text(encoding="utf-8").lower()
    assert yaml.safe_load(Path("configs/memory_quiz.yaml").read_text(encoding="utf-8"))["seasons"]

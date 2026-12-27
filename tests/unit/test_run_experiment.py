import pytest

from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.agent_run import (
    SAVED,
    AgentRun,
    CallRecord,
    Remark,
    as_record,
    conclusion,
    describe_run,
)
from whyfail.application.ports import RunStats
from whyfail.application.run_experiment import run_cases, setup_name, summarise_runs
from whyfail.domain.causes import Action, DataState, FaultyPart, GameState
from whyfail.domain.diagnosis import DataReport, Diagnosis, GameReport
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import Measure

HIDDEN = Label(LabelKind.HIDDEN)
WRONG, RUNS, SAME = DataState.WRONG, FaultyPart.RUNS, GameState.SAME
DATA = DataReport("Batters change ends.", WRONG, RUNS, (Measure.SWAPS_WITHOUT_RUN,))
RUN = AgentRun(
    "case_001",
    HIDDEN,
    "split",
    "fake",
    "ALERT in period B.",
    calls=(
        CallRecord("worst_matches", {"period": "B"}, "Check 1. worst\nA | 8", 1, "data"),
        CallRecord("find_bug", {}, "Not possible: there is no function find_bug", None, "data"),
        CallRecord("submit_answer", {"data": "wrong"}, SAVED, None, "data"),
        CallRecord("submit_answer", {"action": "repair"}, SAVED, None, "action"),
    ),
    said=(Remark("Très\u2028bien\n", after=1), Remark("I am sure.", after=3)),
    reports={"data": DATA},
    answer=Diagnosis("Runs are lost.", WRONG, RUNS, SAME, Action.REPAIR, (Measure.TOTAL,)),
    season_guess="IPL 2020",
    stats=RunStats(replies=3, input_tokens=300, output_tokens=30, seconds=1.5),
)


class FakeAgent:
    name = "split"

    def __init__(self, runs):
        self._runs = list(runs)

    def investigate(self, case, label):
        run = self._runs.pop(0)
        if isinstance(run, Exception):
            raise run
        return run


@pytest.fixture
def log(tmp_path):
    return JsonlRunLog(tmp_path / "new folder/fake.jsonl")


def test_a_saved_run_comes_back(log):
    assert log.read() == []
    log.add(as_record(RUN))
    (record,) = log.read()
    assert record.pop("saved_at")
    assert record["answer"] == {
        "cause": "data_broke",
        "reason": "Runs are lost.",
        "data": "wrong",
        "faulty_part": "runs",
        "game": "same",
        "action": "repair",
        "evidence": ["total"],
    }
    assert record["reports"]["data"]["evidence"] == ["swaps_without_run_10"]
    assert record["calls"][0]["arguments"] == {"period": "B"}
    assert [call["asked_by"] for call in record["calls"]] == ["data", "data", "data", "action"]
    assert record["said"][0] == {"text": "Très\u2028bien\n", "after": 1}
    assert (record["alert"], record["seconds"]) == ("ALERT in period B.", 1.5)
    changed = {name: record[name] for name in ("answer", "reports")}  # lists instead of tuples
    assert record == {**as_record(RUN), **changed}


@pytest.mark.parametrize("half", [b'{"case": "case_0', '{"case": "é'.encode()[:-1]])
def test_half_a_line_does_not_count(log, half):
    """The computer stopped in the middle of a line. The next line must not become broken too."""
    log.add(as_record(RUN))
    with log._path.open("ab") as file:
        file.write(half)
    assert len(log.read()) == 1
    log.add({**as_record(RUN), "case": "case_002"})
    assert [one["case"] for one in log.read()] == ["case_001", "case_002"]
    assert b"\n\n" not in log._path.read_bytes()


def test_every_run_is_saved_before_the_next_one_starts(log):
    """After a crash in the second case, the first one is still there."""
    runs = run_cases(FakeAgent([RUN, RuntimeError("crash")]), ["a", "b"], HIDDEN, log, "abc")
    next(runs)
    assert [(one["case"], one["setup"]) for one in log.read()] == [("case_001", "abc")]
    with pytest.raises(RuntimeError):
        next(runs)
    assert len(log.read()) == 1


def test_the_setup_name_changes_with_every_word():
    name = setup_name({"system": "Find the cause."}, {"temperature": 0})
    assert name == setup_name({"system": "Find the cause."}, {"temperature": 0})
    assert name != setup_name({"system": "Find the cause!"}, {"temperature": 0})
    assert name != setup_name({"system": "Find the cause."}, {"temperature": 1})
    assert len(name) == 8


def test_the_summary_counts_answers_and_costs():
    failed = {**as_record(RUN), "answer": None, "error": "no reply", "calls": []}
    summary = summarise_runs([as_record(RUN), failed])
    assert (summary["runs"], summary["answered"], summary["failed"]) == (2, 1, 1)
    assert summary["checks_per_run"] == 0.5  # a refused call is not a check
    assert (summary["replies_per_run"], summary["seconds_per_run"]) == (3, 1.5)


def test_a_run_can_be_read_as_text():
    text = describe_run(as_record(RUN))
    title = "case_001, fake, split agent, season: hidden"
    assert text.startswith(f"{title}\n\n    ALERT in period B.\n")
    # What the LLM said stands at the right place between its calls.
    parts = ["--- Question: data ---"]
    parts += ["Check 1: worst_matches(period=B)\n    Check 1. worst\n    A | 8", "Très"]
    parts += ["Not accepted: find_bug()\n    Not possible", "Saved: submit_answer(data=wrong)\n"]
    parts += ["--- Question: action ---", "I am sure.", "Saved: submit_answer(action=repair)\n"]
    parts += ["Answer: data_broke, faulty part: runs, action: repair, evidence: total"]
    places = [text.index(part) for part in parts]
    assert places == sorted(places)
    assert "Reason: Runs are lost." in text
    assert text.endswith("Guess for the hidden season: IPL 2020")
    failed = describe_run({**as_record(RUN), "error": "no reply"})
    assert "Failed: no reply" in failed
    assert "Finished without an answer" in describe_run({**as_record(RUN), "answer": None})


def test_a_report_has_a_short_conclusion():
    assert conclusion(DATA) == "wrong, faulty part: runs"
    assert conclusion(GameReport("", GameState.ENDS_LOWER, ())) == "ends_lower"

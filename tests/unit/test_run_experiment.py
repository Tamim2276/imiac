import pytest

from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.agent_run import (
    SAVED,
    AgentRun,
    CallRecord,
    Remark,
    as_record,
    describe_run,
)
from whyfail.application.ports import RunStats
from whyfail.application.run_experiment import run_cases, setup_name, summarise_runs
from whyfail.domain.causes import Action, Cause, FaultyPart
from whyfail.domain.diagnosis import Diagnosis
from whyfail.domain.labels import Label, LabelKind

HIDDEN = Label(LabelKind.HIDDEN)
RUN = AgentRun(
    "case_001",
    HIDDEN,
    "normal",
    "fake",
    "ALERT in period B.",
    calls=(
        CallRecord("compare_periods", {"measure": "total"}, "Check 1. total\nA | 8", 1),
        CallRecord("find_bug", {}, "Not possible: there is no function find_bug"),
        CallRecord("submit_answer", {"cause": "data_broke"}, SAVED),
    ),
    said=(Remark("Très\u2028bien\n", after=1), Remark("I am sure.", after=2)),
    answer=Diagnosis(Cause.DATA_BROKE, FaultyPart.RUNS, Action.REPAIR, (1,), "Runs are lost."),
    season_guess="IPL 2020",
    stats=RunStats(replies=3, input_tokens=300, output_tokens=30, seconds=1.5),
)


class FakeAgent:
    name = "normal"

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
        "faulty_part": "runs",
        "action": "repair",
        "evidence": [1],
        "reason": "Runs are lost.",
    }
    assert record["calls"][0]["arguments"] == {"measure": "total"}
    assert record["said"][0] == {"text": "Très\u2028bien\n", "after": 1}
    assert (record["alert"], record["seconds"]) == ("ALERT in period B.", 1.5)
    assert record == {**as_record(RUN), "answer": record["answer"]}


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
    title = "case_001, fake, normal agent, season: hidden"
    assert text.startswith(f"{title}\n\n    ALERT in period B.\n")
    # What the LLM said stands at the right place between its calls.
    parts = ["Check 1: compare_periods(measure=total)\n    Check 1. total\n    A | 8", "Très"]
    parts += ["Refused: find_bug()", "I am sure.", "Answer: data_broke"]
    places = [text.index(part) for part in parts]
    assert places == sorted(places)
    assert "submit_answer" not in text  # the accepted answer is shown at the end, not as a call
    assert "Answer: data_broke, faulty part: runs, action: repair, evidence: checks 1" in text
    assert "Reason: Runs are lost." in text
    assert text.endswith("Guess for the hidden season: IPL 2020")
    failed = describe_run({**as_record(RUN), "error": "no reply"})
    assert "Failed: no reply" in failed
    assert "Finished without an answer" in describe_run({**as_record(RUN), "answer": None})

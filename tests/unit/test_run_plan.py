"""The plan of all runs: what comes first, what is left, and what happens after a problem."""

import pytest

from whyfail.adapters.jsonl_run_log import JsonlRunLog
from whyfail.application.agent_questions import AgentKind
from whyfail.application.agent_run import AgentRun
from whyfail.application.ports import RunStats
from whyfail.application.run_experiment import (
    NoAnswerError,
    PlannedRun,
    RunStep,
    find_first_run,
    finished_part,
    left_to_do,
    plan_runs,
    run_plan,
    show_progress,
)
from whyfail.domain.labels import Label, LabelKind

NORMAL, BLIND = AgentKind.NORMAL, AgentKind.BLIND_FIRST
HIDDEN, FAMOUS, FACT = (
    LabelKind.HIDDEN,
    LabelKind.FAMOUS_WRONG,
    LabelKind.FAMOUS_WRONG_WITH_FACT,
)
SETUPS = {kind: f"setup of {kind}" for kind in AgentKind}
CASES = ["a", "b", "c", "d"]
BOTH = ("local", "gemini")
STEPS = [
    RunStep((NORMAL,), (HIDDEN, FAMOUS), BOTH),
    RunStep((BLIND,), (FAMOUS,), BOTH),
    RunStep((NORMAL,), (FACT,), ("local",)),
    RunStep((NORMAL,), (HIDDEN,), BOTH, cases=2, times=2),
]


def label(case, kind):
    if kind is HIDDEN:
        return Label(kind)
    return Label(kind, "IPL 2023", "A new rule." if kind is FACT else None)


def plan_for(llm="gemini", steps=STEPS):
    return plan_runs(steps, llm, CASES, label)


class FakeAgent:
    """Every run takes 2 seconds. `problems` are the numbers of the runs that fail."""

    def __init__(self, problems=()):
        self._problems = set(problems)
        self.runs = []

    def __call__(self, run):
        self.runs.append(run)
        error = "no reply" if len(self.runs) in self._problems else ""
        return AgentRun(
            run.case, run.label, run.agent, "fake", stats=RunStats(seconds=2.0), error=error
        )


@pytest.fixture
def log(tmp_path):
    return JsonlRunLog(tmp_path / "fake.jsonl")


def do(plan, agent, log, pauses=(1, 10, 100)):
    waited = []
    todo = left_to_do(plan, log.read(), SETUPS)
    records = list(run_plan(todo, agent, SETUPS, log, pauses, waited.append))
    return records, waited


def test_the_plan_finishes_one_case_after_the_other():
    plan = plan_for()
    first = [(run.case, run.label.kind) for run in plan[:4]]
    assert first == [("a", HIDDEN), ("a", FAMOUS), ("b", HIDDEN), ("b", FAMOUS)]
    assert [run.agent for run in plan].index(BLIND) == 8  # after all runs of the first step
    # The luck test needs a second run. The first one is already in the plan.
    assert plan[12:] == [PlannedRun(case, NORMAL, Label(HIDDEN), time=2) for case in ("a", "c")]
    assert len(plan) == len(set(plan)) == 14


def test_only_the_local_llm_gets_the_fact_test():
    facts = [run.label.fact for run in plan_for("local") if run.label.kind is FACT]
    assert facts == ["A new rule."] * len(CASES)
    assert not [run for run in plan_for("gemini") if run.label.kind is FACT]


def test_finished_runs_are_skipped(log):
    plan, agent = plan_for(), FakeAgent()
    do(plan[:5], agent, log)
    assert left_to_do(plan, log.read(), SETUPS) == plan[5:]
    do(plan, agent, log)
    assert agent.runs == plan  # every run once, in the right order
    assert left_to_do(plan, log.read(), SETUPS) == []
    assert do(plan, agent, log) == ([], [])


def test_new_texts_make_old_runs_worthless(log):
    plan = plan_for()
    do(plan, FakeAgent(), log)
    new = {**SETUPS, BLIND: "new texts"}
    assert {run.agent for run in left_to_do(plan, log.read(), new)} == {BLIND}


def test_a_failed_run_is_repeated_after_a_pause(log):
    plan, agent = plan_for()[:3], FakeAgent(problems=[2])
    records, waited = do(plan, agent, log)
    assert agent.runs == [plan[0], plan[1], plan[1], plan[2]]
    assert waited == [1]
    assert [bool(one["error"]) for one in records] == [False, True, False, False]
    assert len(log.read()) == 4  # the problem is in the log, too
    assert left_to_do(plan, log.read(), SETUPS) == []


def test_the_pauses_get_longer_and_start_again_after_a_success(log):
    plan, agent = plan_for()[:4], FakeAgent(problems=[1, 2, 3, 5])
    _, waited = do(plan, agent, log)
    # The first run fails twice, the second one once. Later, there is a new problem.
    assert waited == [1, 10, 100, 1]
    assert left_to_do(plan, log.read(), SETUPS) == [plan[0]]  # for the next start


def test_without_an_answer_for_a_long_time_the_program_stops(log):
    agent = FakeAgent(problems=range(1, 100))
    with pytest.raises(NoAnswerError, match="no reply"):
        do(plan_for(), agent, log)
    assert len(agent.runs) == len(log.read()) == 4  # after every pause one more try


def test_blind_first_continues_the_first_hidden_run(log):
    plan = plan_for()
    assert find_first_run(log.read(), "a", SETUPS[NORMAL]) is None
    do(plan, FakeAgent(problems=[1]), log)
    found = find_first_run(log.read(), "a", SETUPS[NORMAL])
    hidden = [one for one in log.read() if (one["case"], one["label"]) == ("a", "hidden")]
    assert [bool(one["error"]) for one in hidden] == [True, False, False]
    assert found == hidden[1]
    assert find_first_run(log.read(), "a", "new texts") is None


def test_progress_shows_what_is_left(log):
    plan = plan_for()
    do(plan[:3], FakeAgent(problems=[2]), log)
    table = show_progress(plan, log.read(), SETUPS).set_index(["agent", "label"])
    hidden, famous = table.loc[("normal", "hidden")], table.loc[("normal", "famous_wrong")]
    assert (hidden["planned"], hidden["finished"], hidden["failed"]) == (6, 2, 0)
    assert (famous["planned"], famous["finished"], famous["failed"]) == (4, 1, 1)
    assert hidden["seconds per run"] == 2
    assert hidden["hours left"] == pytest.approx(4 * 2 / 3600)
    blind = table.loc[("blind_first", "famous_wrong")]
    assert blind["finished"] == 0
    assert blind[["seconds per run", "hours left"]].isna().all()  # nobody knows it yet


def test_a_part_is_finished_only_once(log):
    plan, seen, parts = plan_for(), [], []
    for record in run_plan(plan, FakeAgent(problems=[4]), SETUPS, log, [1], lambda _: None):
        seen.append(record)
        if part := finished_part(plan, seen, SETUPS):
            parts.append((len(seen), part[0]["agent"], part[0]["label"], len(part)))
    # The fourth run failed and was repeated. So the numbers are one higher than in the plan, and
    # the failed run belongs to its part. The second runs of the luck test are the last part.
    assert parts == [
        (8, "normal", "hidden", 4),
        (9, "normal", "famous_wrong", 5),
        (13, "blind_first", "famous_wrong", 4),
        (15, "normal", "hidden", 4),
    ]

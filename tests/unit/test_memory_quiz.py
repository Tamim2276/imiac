import pytest
from fakes import FakeChat, call

from whyfail.application.check_llm import CallTestResult
from whyfail.application.llm_report import LLMReport
from whyfail.application.memory_quiz import QuizQuestion, is_right, run_quiz
from whyfail.application.ports import ChatError, Reply, RunStats

UAE = QuizQuestion("ground", "IPL 2020", "Where?", (("uae", "united arab emirates"),))
TEAMS = (("gujarat titans",), ("lucknow super giants",))


@pytest.mark.parametrize(
    ("answer", "accepted", "right"),
    [
        ("United Arab Emirates (UAE)", UAE.accepted, True),
        ("the U.A.E", UAE.accepted, False),
        ("India", UAE.accepted, False),
        ("Lucknow Super Giants, Gujarat Titans", TEAMS, True),
        ("Gujarat Titans", TEAMS, False),
        ("2 bouncers", (("2", "two"),), True),
        ("12", (("2", "two"),), False),
        ("unknown", UAE.accepted, False),
        ("", UAE.accepted, False),
    ],
)
def test_marking(answer, accepted, right):
    assert is_right(answer, accepted) is right


def test_quiz_uses_a_new_session_for_every_question():
    chat = FakeChat([[call("answer", text="UAE")], [Reply(text="It was India.")]])
    first, second = run_quiz(chat, [UAE, UAE])
    assert (first.answer, first.right) == ("UAE", True)
    assert (second.answer, second.right) == ("It was India.", False)
    assert [name for name, _ in chat.received] == ["start", "send", "close"] * 2


def test_an_error_is_a_wrong_answer():
    (result,) = run_quiz(FakeChat([[ChatError("no reply")]]), [UAE])
    assert (result.answer, result.right) == ("error: no reply", False)


def test_report_adds_everything_up():
    (quiz,) = run_quiz(FakeChat([[call("answer", text="UAE")]]), [UAE])
    calls = (
        CallTestResult("a", "", RunStats(replies=2, seconds=3.0)),
        CallTestResult("b", "wrong", RunStats(replies=1, seconds=0.5)),
    )
    summary = LLMReport("m", calls, (quiz,), gpu_share=0.5).summary()
    assert (summary["calls_passed"], summary["calls_total"]) == (1, 2)
    assert (summary["quiz_right"], summary["quiz_total"]) == (1, 1)
    assert (summary["gpu_percent"], summary["seconds_per_reply"]) == (50, 1.0)

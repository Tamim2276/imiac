import pandas as pd
import pytest
from fakes import FakeChat, call

from whyfail.application.check_llm import CallTestResult
from whyfail.application.llm_report import LLMReport
from whyfail.application.memory_quiz import (
    DIRECTIONS,
    TRIES,
    QuizQuestion,
    SeasonRules,
    choose_seasons,
    describe_quiz,
    direction_of,
    is_right,
    quiz_table,
    read_number,
    run_quiz,
    season_scores,
)
from whyfail.application.ports import ChatError, Reply, RunStats

UAE = QuizQuestion("ground", "IPL 2020", "Where?", (("uae", "united arab emirates"),))
TOTAL = QuizQuestion("average_total", "IPL 2020", "How many?", number=169.5, within=5)
CHANGE = QuizQuestion("change", "IPL 2020", "Higher?", number=-0.8, within=5, counts=False)
SPECIAL = QuizQuestion("special", "IPL 2020", "What was special?", counts=False)
DIRECTION = QuizQuestion(
    "direction", "IPL 2020", "Higher?", (("same",),), choices=DIRECTIONS, counts=False
)
TEAMS = (("gujarat titans",), ("lucknow super giants",))
RULES = SeasonRules(llm="large", league="IPL", count=2, known=3, same=5)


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


@pytest.mark.parametrize(
    ("answer", "number"),
    [
        ("165", 165),
        ("About 164.5 runs in 2020", 164.5),  # a year is no total
        ("160-170", None),  # no clear answer
        ("unknown", None),
        ("-12", -12),
        ("\u221212", -12),
        ("12 runs lower", -12),
        ("+12 runs", 12),
        ("0", 0),
    ],
)
def test_reading_a_number(answer, number):
    assert read_number(answer) == number


@pytest.mark.parametrize(
    ("question", "answer", "right"),
    [
        (TOTAL, "174.5", True),
        (TOTAL, "175", False),
        (TOTAL, "unknown", False),
        (CHANGE, "3 runs lower", True),
        (SPECIAL, "It was played in the UAE.", False),  # nobody marks this one
    ],
)
def test_marking_a_question(question, answer, right):
    assert question.is_answered_by(answer) is right


def test_quiz_uses_a_new_session_for_every_question():
    chat = FakeChat([[call("answer", text="UAE")], [Reply(text="It was India.")]])
    first, second = run_quiz(chat, [UAE, UAE])
    assert (first.answer, first.right) == ("UAE", True)
    assert (second.answer, second.right) == ("It was India.", False)
    assert [name for name, _ in chat.received] == ["start", "send", "close"] * 2


def test_a_question_with_choices_allows_no_other_answer():
    class Chat(FakeChat):
        offered = []

        def start(self, system, functions):
            super().start(system, functions)
            self.offered.append(functions[0].parameters["properties"]["text"])

    chat = Chat([[call("answer", text="same")], [call("answer", text="UAE")]])
    first, _ = run_quiz(chat, [DIRECTION, UAE])
    assert first.right
    assert chat.offered == [
        {"type": "string", "enum": ["higher", "lower", "same"]},
        {"type": "string"},
    ]
    assert ["unknown" in system for system in chat.systems] == [False, True]


def test_after_a_lost_connection_the_question_is_asked_again():
    chat = FakeChat([[ChatError("no reply")], [call("answer", text="UAE")]])
    (result,) = run_quiz(chat, [UAE])
    assert (result.answer, result.right) == ("UAE", True)
    assert result.stats.replies == 2


def test_an_error_is_a_wrong_answer():
    (result,) = run_quiz(FakeChat([[ChatError("no reply")]] * TRIES), [UAE])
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


def test_the_score_of_a_season_is_the_average_of_all_rounds():
    questions = [UAE, TOTAL, CHANGE, SPECIAL, DIRECTION]
    answers = [["UAE", "170", "10", "no\nfans", "same"], ["India", "170", "4", "no fans", "same"]]
    rounds = [
        run_quiz(FakeChat([[call("answer", text=text)] for text in texts]), questions)
        for texts in answers
    ]
    table = quiz_table("large", questions, rounds)
    assert table["answer"].tolist()[3] == "no fans"  # one line in the CSV file
    assert table["value"].tolist()[1:3] == [170, 10]
    # Nobody can say if "no fans" is right. The change of 10 runs is wrong.
    assert table["right"].tolist()[:5] == [True, True, False, None, True]
    (row,) = season_scores(table).to_dict("records")
    assert row == {
        **{"llm": "large", "season": "IPL 2020", "score": 1.5},
        **{"believed_direction": "same", "believed_change": 7, "real_change": -0.8},
    }
    assert "large: totals" in describe_quiz(season_scores(table))


def test_without_a_clear_answer_the_direction_is_mixed():
    rounds = [
        run_quiz(FakeChat([[call("answer", text=text)]]), [DIRECTION]) for text in ("same", "lower")
    ]
    table = quiz_table("large", [DIRECTION], rounds).assign(counts=True)
    assert season_scores(table)["believed_direction"].tolist() == ["mixed"]


@pytest.mark.parametrize(
    ("change", "direction"),
    [(5, "higher"), (4.9, "same"), (0, "same"), (-4.9, "same"), (-5, "lower")],
)
def test_direction_of_a_change(change, direction):
    assert direction_of(change, 5) == direction


def make_scores(**seasons):
    """`IPL_2023=(4, "higher", 20, 18)`: score, what the LLM believes in, and the real change."""
    names = ("score", "believed_direction", "believed_change", "real_change")
    rows = [
        {"llm": "large", "season": season.replace("_", " "), **dict(zip(names, row, strict=True))}
        for season, row in seasons.items()
    ]
    return pd.DataFrame(rows)


def test_famous_seasons_are_known_and_have_the_largest_rises():
    scores = make_scores(
        IPL_2009=(5, "lower", -20, -13),  # a fall fits only a few alerts
        IPL_2010=(5, "higher", None, 8),
        IPL_2017=(5, "higher", 25, 0),  # the LLM is wrong
        IPL_2018=(5, "higher", None, 9),
        IPL_2022=(2, "higher", 30, 7),  # not known well
        IPL_2023=(4, "higher", 20, 18),
        BPL_2025=(5, "higher", 40, 9),  # another league
    )
    famous, quiet = choose_seasons(scores, RULES)
    assert famous == ["IPL 2023", "IPL 2018"]
    assert quiet == []


def test_quiet_seasons_have_no_change_and_the_lowest_scores():
    scores = make_scores(
        IPL_2008=(0, None, None, None),  # nothing came before the first season
        IPL_2012=(4, "same", 0, 0),
        IPL_2013=(3, "same", -4, -2),
        IPL_2014=(3, "same", None, 1),
        IPL_2015=(1, "higher", 9, 2),  # the LLM believes in a change
        IPL_2016=(1, "same", 0, 7),  # there was a change
        IPL_2017=(1, "mixed", 0, 0),
        BPL_2013=(0, "same", 0, 0),
    )
    other = scores.assign(llm="small", score=0)
    famous, quiet = choose_seasons(pd.concat([other, scores]), RULES)
    assert quiet == ["IPL 2014", "IPL 2013"]
    assert famous == []

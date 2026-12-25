from fakes import FakeChat, call

from whyfail.application.check_llm import (
    FUNCTIONS,
    CallTest,
    Step,
    find_problem,
    make_call_tests,
    run_call_tests,
)
from whyfail.application.ports import ChatError, FunctionResult, Reply

COPY = CallTest(
    "copy",
    "Look up match Match_0231. Then report its venue.",
    (
        Step("look_up_match", {"match": "Match_0231"}, "match | venue\nMatch_0231 | Venue_07"),
        Step("report_match", {"venue": "Venue_07", "error": -19.37}),
    ),
)


def perfect_replies(test):
    return [call(step.function, **step.arguments) for step in test.steps]


def test_a_perfect_llm_passes_every_test():
    tests = make_call_tests(20, seed=1)
    results = run_call_tests(FakeChat([perfect_replies(test) for test in tests]), tests)
    assert len(results) == 20
    assert all(result.passed for result in results)


def test_tests_repeat_with_the_same_seed_only():
    assert make_call_tests(20, seed=1) == make_call_tests(20, seed=1)
    assert make_call_tests(20, seed=1) != make_call_tests(20, seed=2)


def test_half_of_the_tests_copy_values_that_are_in_the_result():
    copies = [test for test in make_call_tests(20, seed=1) if len(test.steps) == 2]
    assert len(copies) == 10
    for test in copies:
        look_up, report = test.steps
        row = next(
            line for line in look_up.result.splitlines() if report.arguments["match"] in line
        )
        assert all(str(value) in row for value in report.arguments.values())


def test_every_expected_call_fits_its_function():
    required = {function.name: set(function.parameters["required"]) for function in FUNCTIONS}
    for test in make_call_tests(20, seed=1):
        for step in test.steps:
            assert set(step.arguments) == required[step.function]


def test_the_result_goes_back_with_the_id_of_the_call():
    chat = FakeChat([[call("look_up_match", "id-7", match="Match_0231"), Reply(text="done")]])
    run_call_tests(chat, [COPY])
    sent = dict(chat.received)["results"]
    assert sent == [FunctionResult("id-7", "look_up_match", COPY.steps[0].result)]


def test_problems_are_explained():
    step = COPY.steps[1]
    good = {"venue": "Venue_07", "error": -19.37}
    two_calls = Reply(calls=call("report_match", **good).calls * 2)
    assert find_problem(call("report_match", **good), step) == ""
    assert "Venue_7" in find_problem(call("report_match", **{**good, "venue": "Venue_7"}), step)
    assert "19.37" in find_problem(call("report_match", **{**good, "error": 19.37}), step)
    assert "look_at_rows" in find_problem(call("look_at_rows", **good), step)
    assert "only text" in find_problem(Reply(text="Venue seven"), step)
    assert "2 function calls" in find_problem(two_calls, step)


def test_whole_numbers_may_arrive_as_decimals():
    step = Step("look_at_rows", {"rows": 12})
    assert find_problem(call("look_at_rows", rows=12.0), step) == ""


def test_an_error_fails_one_test_and_the_next_test_still_runs():
    chat = FakeChat([[ChatError("no reply")], perfect_replies(COPY)])
    first, second = run_call_tests(chat, [COPY, COPY])
    assert (first.passed, first.problem) == (False, "error: no reply")
    assert second.passed
    assert [name for name, _ in chat.received].count("close") == 2

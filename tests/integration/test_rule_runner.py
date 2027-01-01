"""The code of an LLM runs in the real box: right counts, clear errors, and no harm to others."""

from pathlib import Path

import pandas as pd
import pytest

from whyfail.adapters.python_box import PythonBox
from whyfail.adapters.rule_runner import BoxRuleRunner
from whyfail.application.write_rules import Rule

FOLDER = Path(__file__).parents[2] / "tools/python_box"
pytestmark = pytest.mark.skipif(
    not (FOLDER / "node_modules").exists(), reason="the box is not installed"
)
INNINGS = pd.DataFrame({"match": ["Match_02", "Match_01"], "runs_10": [7, 3]})
BALLS = pd.DataFrame(
    {
        "match": ["Match_01"] * 2 + ["Match_02"] * 2,
        "over": [1, 2, 1, 2],
        "runs": [1, 2, 3, 4],
        "wicket": [True, False, False, False],
    }
)
CODES = {
    "sum_of_runs": "def count(match, balls):\n    return balls.runs.sum()",
    "changes_data": "def count(match, balls):\n    balls['runs'] = 100\n    match['runs_10'] = 9\n"
    "    return 0",
    "difference": "def count(match, balls):\n    return abs(match['runs_10'] - balls.runs.sum())",
    "yes_or_no": "def count(match, balls):\n    return balls.wicket.any()",
    "uses_numpy": "def count(match, balls):\n    return np.int64(len(pd.unique(balls.over)))",
    "wrong_name": "def count(match, balls):\n    return balls.run.sum()",
    "no_function": "x = 1",
    "no_number": "def count(match, balls):\n    return None",
    "below_0": "def count(match, balls):\n    return -1",
    "too_slow": "def count(match, balls):\n    while True: pass",
    "after_that": "def count(match, balls):\n    return balls.runs.sum()",
}


def test_every_rule_gets_its_own_count_or_error():
    rules = [Rule(name, "", "", "", code) for name, code in CODES.items()]
    counts = BoxRuleRunner(lambda: PythonBox(FOLDER, seconds=3)).count(rules, INNINGS, BALLS)
    assert counts.table.index.tolist() == ["Match_02", "Match_01"]
    assert counts.table.to_dict("list") == {
        "sum_of_runs": [7.0, 3.0],
        "changes_data": [0.0, 0.0],
        "difference": [0.0, 0.0],
        "yes_or_no": [0.0, 1.0],
        "uses_numpy": [2.0, 2.0],
        "after_that": [7.0, 3.0],
    }
    problems = {
        "wrong_name": "'DataFrame' object has no attribute 'run'",
        "no_function": "name 'count' is not defined",
        "no_number": "TypeError",
        "below_0": "0 or larger",
        "too_slow": "ran for more than 3 s",
    }
    assert set(counts.errors) == set(problems)
    for name, problem in problems.items():
        assert problem in counts.errors[name]

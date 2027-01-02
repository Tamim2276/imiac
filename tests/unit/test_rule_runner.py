"""The box cannot always start at once, for example when the computer has no free memory."""

import pandas as pd
import pytest

from whyfail.adapters.python_box import BoxError, BoxReply
from whyfail.adapters.rule_runner import BoxRuleRunner
from whyfail.application.write_rules import Rule

INNINGS = pd.DataFrame({"match": ["Match_01"]})
BALLS = pd.DataFrame({"match": ["Match_01"], "runs": [4]})
RULES = [Rule("sum", "one_row", "", "", "code")]


class Box:
    """Fails to start as often as `problems` says."""

    problems = 0
    closed = 0

    def open(self, _tables):
        if Box.problems:
            Box.problems -= 1
            raise BoxError("the box did not start")

    def run(self, _code):
        return BoxReply(output=[4.0], final=True)

    def close(self):
        Box.closed += 1


def test_it_waits_and_starts_the_box_again():
    Box.problems, Box.closed, pauses = 2, 0, []
    counts = BoxRuleRunner(Box, pauses.append).count(RULES, INNINGS, BALLS)
    assert counts.table["sum"].tolist() == [4.0]
    assert counts.errors == {}
    assert pauses == [20.0, 20.0]
    assert Box.closed == 3


def test_it_gives_up_after_three_starts():
    Box.problems, pauses = 9, []
    with pytest.raises(BoxError, match="did not start"):
        BoxRuleRunner(Box, pauses.append).count(RULES, INNINGS, BALLS)
    assert len(pauses) == 2

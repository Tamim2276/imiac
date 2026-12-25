from collections.abc import Mapping

import numpy as np
import pytest
from fakes import make_matches
from pandas.testing import assert_frame_equal

from whyfail.application.match_bugs import (
    Alert,
    BugSettings,
    CannotCopyError,
    copy_direction,
    measure_alert,
)
from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug
from whyfail.domain.innings import Matches

SIZES: Mapping[Bug, float] = dict.fromkeys(Bug, 0.5)
SETTINGS = BugSettings(size_step=0.01, largest_size=SIZES, closest=1.0)


def predict(matches):
    """The old model: 80 more runs come after 10 overs, and every wicket costs 5 runs."""
    return (matches["runs_10"] - 5 * matches["wickets_10"] + 80).to_numpy()


@pytest.fixture
def normal():
    """The real totals follow the same rule, so the model makes no error."""
    matches = make_matches({2020: 0}, matches=40)
    return Matches(matches.innings.assign(total=predict(matches.innings)), matches.balls)


def test_the_alert_is_measured_with_the_balls(normal):
    """The runs after 10 overs must come from the balls, because the bugs are there."""
    assert measure_alert(normal, predict).direction == 0
    without_runs = Matches(normal.innings, normal.balls.assign(runs=0))
    lost = normal.innings["runs_10"].mean()
    alert = measure_alert(without_runs, predict)
    assert alert.direction == pytest.approx(-lost)
    assert alert.average_error == pytest.approx(lost)


@pytest.mark.parametrize(
    ("bug", "direction"),
    [
        (Bug.MISSING_BALLS, -15),
        (Bug.REPEATED_BALLS, 15),
        (Bug.LOST_RUNS, -15),
        (Bug.REPEATED_WICKETS, -6),
    ],
)
def test_every_bug_can_copy_a_change(normal, bug, direction):
    broken = copy_direction(normal, predict, bug, direction, SETTINGS, seed=1)
    assert broken.alert.direction == pytest.approx(direction, abs=1)
    assert 0 < broken.size <= 0.5
    # The result belongs together: this size gives these balls, and these balls give this alert.
    assert_frame_equal(broken.matches.balls, add_bug(normal.balls, bug, broken.size, seed=1))
    assert measure_alert(broken.matches, predict) == broken.alert


def test_the_direction_counts_and_not_the_average_error(normal):
    """Half of the matches get 20 runs of good luck, the others 20 runs of bad luck."""
    luck = np.where(normal.innings.index % 2, 20, -20)
    lucky = Matches(normal.innings.assign(total=normal.innings["total"] + luck), normal.balls)
    assert measure_alert(lucky, predict) == Alert(average_error=20, direction=0)
    with_luck = copy_direction(lucky, predict, Bug.LOST_RUNS, -15, SETTINGS, seed=1)
    without_luck = copy_direction(normal, predict, Bug.LOST_RUNS, -15, SETTINGS, seed=1)
    assert with_luck.size == without_luck.size


def test_no_other_size_is_closer(normal):
    best = copy_direction(normal, predict, Bug.LOST_RUNS, -15, SETTINGS, seed=1)
    for size in (best.size - 0.01, best.size + 0.01):
        other = Matches(normal.innings, add_bug(normal.balls, Bug.LOST_RUNS, size, seed=1))
        gap = abs(measure_alert(other, predict).direction + 15)
        assert gap >= abs(best.alert.direction + 15)


@pytest.mark.parametrize("bug", Bug)
def test_a_bug_never_changes_the_real_total(normal, bug):
    direction = 10 if bug is Bug.REPEATED_BALLS else -5
    broken = copy_direction(normal, predict, bug, direction, SETTINGS, seed=1)
    assert_frame_equal(broken.matches.innings, normal.innings)


def test_an_impossible_direction_is_an_error(normal):
    """Missing balls make the prediction too low, never too high."""
    with pytest.raises(CannotCopyError, match="missing_balls cannot copy a direction of 15.0"):
        copy_direction(normal, predict, Bug.MISSING_BALLS, 15, SETTINGS, seed=1)

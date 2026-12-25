import pandas as pd
import pytest
from fakes import make_balls_table
from pandas.testing import assert_frame_equal

from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug
from whyfail.domain.innings import BALL_KEY, state_after_10

every_bug = pytest.mark.parametrize("bug", Bug)


@pytest.fixture
def balls():
    """30 matches. The column `original` shows where a ball went after a bug."""
    table = make_balls_table([f"m{number:02}" for number in range(30)])
    return table.assign(original=table.index)


def hit_balls(balls, broken):
    """The original balls that are now gone, doubled or different."""
    columns = ["runs", "wicket"]
    counts = broken["original"].value_counts().reindex(balls.index, fill_value=0)
    now = broken.drop_duplicates("original").set_index("original")[columns]
    same = (now.reindex(balls.index) == balls[columns]).all(axis=1) & (counts == 1)
    return set(balls.index[~same])


@every_bug
def test_size_0_changes_nothing(balls, bug):
    assert_frame_equal(add_bug(balls, bug, size=0, seed=1), balls)


@every_bug
def test_the_same_seed_hits_the_same_balls(balls, bug):
    first = add_bug(balls, bug, size=0.3, seed=1)
    assert_frame_equal(add_bug(balls, bug, size=0.3, seed=1), first)
    assert hit_balls(balls, add_bug(balls, bug, size=0.3, seed=2)) != hit_balls(balls, first)


@every_bug
def test_the_order_of_the_rows_does_not_matter(balls, bug):
    mixed = balls.sample(frac=1, random_state=3)
    assert_frame_equal(add_bug(mixed, bug, 0.3, seed=1), add_bug(balls, bug, 0.3, seed=1))


@every_bug
def test_a_larger_size_hits_the_same_balls_and_some_more(balls, bug):
    small = hit_balls(balls, add_bug(balls, bug, size=0.2, seed=1))
    large = hit_balls(balls, add_bug(balls, bug, size=0.6, seed=1))
    assert small < large


@every_bug
def test_the_good_balls_stay_as_they_were(balls, bug):
    before = balls.copy()
    add_bug(balls, bug, size=0.5, seed=1)
    assert_frame_equal(balls, before)


@every_bug
def test_the_ball_numbers_do_not_show_the_bug(balls, bug):
    broken = add_bug(balls, bug, size=0.4, seed=1)
    assert not broken.duplicated(BALL_KEY).any()
    over = broken.groupby(["match", "over"])["ball"]
    assert (over.min() == 1).all()
    assert (over.max() == over.size()).all()


def test_the_size_is_the_share_of_the_balls(balls):
    missing = add_bug(balls, Bug.MISSING_BALLS, size=0.2, seed=1)
    assert 1 - len(missing) / len(balls) == pytest.approx(0.2, abs=0.03)
    repeated = add_bug(balls, Bug.REPEATED_BALLS, size=0.2, seed=1)
    assert len(repeated) / len(balls) - 1 == pytest.approx(0.2, abs=0.03)


def test_missing_and_repeated_balls_change_the_number_of_legal_balls(balls):
    """This is their clue. After 10 overs there must be 60 legal balls."""
    assert (state_after_10(balls)["legal_balls_10"] == 60).all()
    missing = state_after_10(add_bug(balls, Bug.MISSING_BALLS, size=0.2, seed=1))
    repeated = state_after_10(add_bug(balls, Bug.REPEATED_BALLS, size=0.2, seed=1))
    assert (missing["legal_balls_10"] < 60).all()
    assert (repeated["legal_balls_10"] > 60).all()


def test_lost_runs_take_only_the_runs_of_the_batter(balls):
    broken = add_bug(balls, Bug.LOST_RUNS, size=0.3, seed=1)
    lost = broken["runs"] < balls["runs"]
    assert (broken.loc[lost, "runs"] == broken.loc[lost, "extras"]).all()
    assert_frame_equal(broken.drop(columns="runs"), balls.drop(columns="runs"))
    # The clue: more balls without a run.
    assert (broken["runs"] == 0).mean() > (balls["runs"] == 0).mean() + 0.1


def test_a_repeated_wicket_is_also_on_the_next_ball(balls):
    broken = add_bug(balls, Bug.REPEATED_WICKETS, size=1, seed=1)
    new = broken["wicket"] & ~balls["wicket"]
    assert new.any()
    assert balls["wicket"].shift()[new].all()
    assert_frame_equal(broken.drop(columns="wicket"), balls.drop(columns="wicket"))
    # The clue: more wickets, but no new batters.
    assert broken["wicket"].sum() > 1.8 * balls["wicket"].sum()


def test_a_wicket_on_the_last_ball_does_not_reach_the_next_match(balls):
    last_of_first_match = balls.index[balls["match"] == "m00"][-1]
    only_one = balls.assign(wicket=balls.index == last_of_first_match)
    assert_frame_equal(add_bug(only_one, Bug.REPEATED_WICKETS, size=1, seed=1), only_one)


def test_the_kinds_of_values_stay_the_same(balls):
    for bug in Bug:
        broken = add_bug(balls, bug, size=0.3, seed=1)
        assert broken.dtypes.to_dict() == balls.dtypes.to_dict(), bug
        assert isinstance(broken.index, pd.RangeIndex), bug

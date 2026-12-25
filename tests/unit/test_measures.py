import pytest
from fakes import make_matches

from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug
from whyfail.domain.measures import CLUES_OF_BUGS, Measure, measure_matches


@pytest.fixture
def good():
    return make_matches({2020: 80}, matches=30)


def averages(good, balls):
    return measure_matches(good.innings, balls).mean()


def test_good_data_follows_the_laws_of_cricket(good):
    found = measure_matches(good.innings, good.balls)
    assert list(found) == list(Measure)
    assert (found["legal_balls_10"] == 60).all()
    assert (found["swaps_without_run_10"] == 0).all()
    # Two batters start, and everyone else comes in after a wicket.
    assert (found["batters_10"] <= found["wickets_10"] + 2).all()
    assert (found["batters_10"] - found["wickets_10"]).mean() > 1.5
    assert found["total"].tolist() == good.innings["total"].tolist()


def test_missing_and_repeated_balls_show_in_the_legal_balls(good):
    assert averages(good, add_bug(good.balls, Bug.MISSING_BALLS, 0.2, seed=1))[
        "legal_balls_10"
    ] == pytest.approx(48, abs=2)
    assert averages(good, add_bug(good.balls, Bug.REPEATED_BALLS, 0.2, seed=1))[
        "legal_balls_10"
    ] == pytest.approx(72, abs=2)


def test_lost_runs_show_in_the_swaps(good):
    """After 1 run the batters change ends. Without the run, the swap looks impossible."""
    found = averages(good, add_bug(good.balls, Bug.LOST_RUNS, 0.2, seed=1))
    assert found["swaps_without_run_10"] > 1
    others = [name for name in Measure if name != Measure.SWAPS_WITHOUT_RUN]
    assert found[others].tolist() == averages(good, good.balls)[others].tolist()


def test_repeated_wickets_show_in_the_batters(good):
    before = averages(good, good.balls)
    after = averages(good, add_bug(good.balls, Bug.REPEATED_WICKETS, 0.8, seed=1))
    assert after["wickets_10"] > before["wickets_10"] + 1
    assert after["batters_10"] == before["batters_10"]


def test_the_order_of_the_rows_does_not_matter(good):
    balls = add_bug(good.balls, Bug.LOST_RUNS, 0.2, seed=1)
    mixed = balls.sample(frac=1, random_state=3)
    assert averages(good, mixed).tolist() == averages(good, balls).tolist()


def test_every_bug_has_a_clue():
    assert set(CLUES_OF_BUGS) == set(Bug)

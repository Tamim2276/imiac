import pandas as pd
import pytest
from fakes import make_matches

from whyfail.application.ports import BallRecord
from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Bug, FaultyPart
from whyfail.domain.innings import Matches
from whyfail.domain.measures import (
    CLUES_OF_BUGS,
    MEANINGS,
    OF_THE_BALLS,
    Measure,
    measure_matches,
    still_right,
)


@pytest.fixture
def good():
    matches = make_matches({2020: 80}, matches=30)
    return Matches(matches.innings.assign(predicted=150.5), matches.balls)


def averages(good, balls):
    return measure_matches(good.innings, balls).mean()


def test_good_data_follows_the_laws_of_cricket(good):
    found = measure_matches(good.innings, good.balls)
    assert list(found) == list(Measure)
    assert (found["legal_balls_10"] == 60).all()
    assert (found["swaps_without_run_10"] == 0).all()
    assert (found["stays_after_wicket_10"] == 0).all()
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
    same = ["total", "wickets_10", "batters_10", "legal_balls_10", "extra_balls_10"]
    assert found[same].tolist() == averages(good, good.balls)[same].tolist()


def test_repeated_wickets_show_in_the_batters_who_stay(good):
    before = averages(good, good.balls)
    after = averages(good, add_bug(good.balls, Bug.REPEATED_WICKETS, 0.8, seed=1))
    assert after["wickets_10"] > before["wickets_10"] + 1
    assert after["batters_10"] == before["batters_10"]
    assert after["stays_after_wicket_10"] > 1


def test_the_order_of_the_rows_does_not_matter(good):
    balls = add_bug(good.balls, Bug.LOST_RUNS, 0.2, seed=1)
    mixed = balls.sample(frac=1, random_state=3)
    assert averages(good, mixed).tolist() == averages(good, balls).tolist()


def test_every_bug_has_a_clue():
    assert set(CLUES_OF_BUGS) == set(Bug)


def test_every_measure_is_explained():
    assert list(MEANINGS) == list(Measure)


def test_a_bug_moves_only_measures_of_the_balls(good):
    """The final total is official, so no bug can hide a real change there."""
    broken = [add_bug(good.balls, bug, 0.3, seed=1) for bug in Bug]
    before = averages(good, good.balls)
    moved = {
        one for balls in broken for one in Measure if averages(good, balls)[one] != before[one]
    }
    assert moved - set(OF_THE_BALLS) == {Measure.RUNS_LATER}  # the total minus the runs before
    assert Measure.TOTAL not in OF_THE_BALLS


def test_a_bug_never_moves_a_measure_that_is_still_right(good):
    """The prediction comes from the model, so it is not measured here."""
    clean = measure_matches(good.innings, good.balls)
    for bug in Bug:
        broken = measure_matches(good.innings, add_bug(good.balls, bug, 0.5, seed=1))
        right = list(still_right(bug.faulty_part))
        assert right == [Measure.TOTAL]
        assert broken[right].equals(clean[right])


def test_wrong_venues_or_teams_spoil_only_the_prediction():
    spoiled = {Measure.PREDICTED, Measure.PREDICTION_ERROR}
    for part in (FaultyPart.VENUES, FaultyPart.TEAMS):
        assert set(Measure) - set(still_right(part)) == spoiled
    assert still_right(FaultyPart.NONE) == tuple(Measure)


def test_the_measures_of_one_match():
    """Over 1: 1, 0, wide, 4, 0 and a wicket, 6, 0. The next over has only four balls."""
    balls = pd.DataFrame(
        [
            ("m1", 1, 1, "ann", "zoe", 1, 0, True, False),
            ("m1", 1, 2, "bob", "zoe", 0, 0, True, False),
            ("m1", 1, 3, "bob", "zoe", 1, 1, False, False),
            ("m1", 1, 4, "bob", "zoe", 4, 0, True, False),
            ("m1", 1, 5, "bob", "zoe", 0, 0, True, True),
            ("m1", 1, 6, "cat", "zoe", 6, 0, True, False),
            ("m1", 1, 7, "cat", "zoe", 0, 0, True, False),
            ("m1", 2, 1, "ann", "yan", 0, 0, True, False),
            ("m1", 2, 2, "cat", "yan", 0, 0, True, True),
            ("m1", 2, 3, "cat", "yan", 0, 0, True, True),
            ("m1", 2, 4, "dan", "yan", 0, 0, True, True),
        ],
        columns=["match", *BallRecord._fields],
    )
    innings = pd.DataFrame({"match": ["m1"], "total": [150], "predicted": [140.5]})
    assert measure_matches(innings, balls).loc["m1"].to_dict() == {
        "total": 150,
        "predicted": 140.5,
        "prediction_error": -9.5,
        "runs_10": 12,
        "runs_after_10": 138,
        "wickets_10": 4,
        "batters_10": 4,
        "legal_balls_10": 10,
        "extra_balls_10": 1,
        "balls_without_run_10": 7,
        "fours_and_sixes_10": 2,
        # In over 2, cat faces the second ball, although ann did not run.
        "swaps_without_run_10": 1,
        # Then cat is out, and still there for the third ball.
        "stays_after_wicket_10": 1,
    }

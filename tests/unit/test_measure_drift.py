import pytest
from fakes import AverageRunsModel, FakeTracker, make_seasons

from whyfail.application.measure_drift import (
    DriftTest,
    clearly_off,
    clearly_worse,
    describe_drift,
    measure_drift,
    track_drift,
)

# 80 more runs came after 10 overs in every season. Since 2018, it is 110.
SEASONS = {**dict.fromkeys(range(2011, 2018), 80), 2018: 110, 2019: 110, 2020: 110}
TEST = DriftTest("IPL", first_season=2012, old_until=2015)


@pytest.fixture
def model():
    return AverageRunsModel()


@pytest.fixture
def table(model):
    return measure_drift(
        make_seasons(SEASONS), TEST, model, fresh_seasons=2, rule_change=2018, seed=1
    )


def test_there_is_a_row_for_every_season_and_for_both_periods(table):
    assert table["season"].tolist() == [
        *["2016", "2017", "2018", "2019", "2020"],
        *["2016-2017", "2018-2020"],
    ]
    assert table["period"].tolist() == [*["season"] * 5, "before", "after"]
    assert table["matches"].tolist() == [20, 20, 20, 20, 20, 40, 60]


def test_no_model_sees_the_tested_or_later_seasons(table, model):
    old, *fresh = model.trained_on
    assert old == [2012, 2013, 2014, 2015]
    assert fresh == [[2014, 2015], [2015, 2016], [2016, 2017], [2017, 2018], [2018, 2019]]


def test_the_direction_shows_the_change(table):
    old = table.set_index("season")["old_direction"]
    assert old["2017"] == pytest.approx(0)
    assert old["2018"] == pytest.approx(-30)  # 30 runs too low
    fresh = table.set_index("season")["fresh_direction"]
    assert fresh["2018"] == pytest.approx(-30)  # nobody could know it yet
    assert fresh["2019"] == pytest.approx(-15)  # one of its two seasons had the new level
    assert fresh["2020"] == pytest.approx(0)


def test_clear_seasons_are_found(table):
    assert clearly_off(table) == ["2018", "2019", "2020"]
    assert clearly_worse(table) == ["2019", "2020"]  # in 2018 both models are equally wrong


def test_the_average_error_ignores_the_sign(table):
    # Luck is spread evenly from -15 to 15, so its average size is about 7.9.
    first = table.iloc[0]
    assert first["old_error"] == pytest.approx(7.9, abs=0.1)
    assert first["worse_by"] == pytest.approx(0)


def test_other_leagues_are_left_out(model):
    matches = make_seasons(SEASONS).assign(league="BPL")
    with pytest.raises(ValueError):
        measure_drift(matches, TEST, model, fresh_seasons=2, rule_change=2018, seed=1)


def test_the_text_names_the_seasons_that_stand_out(table):
    text = describe_drift(table)
    assert "Average error clearly larger: 2019, 2020" in text
    assert "Direction clearly off: 2018, 2019, 2020" in text
    assert "-30.0 [-" in text
    assert "no season" in describe_drift(table[table["season"] == "2016"])


def test_old_and_fresh_become_two_comparable_runs(table):
    tracker = FakeTracker()
    track_drift(table, TEST, fresh_seasons=2, tracker=tracker)
    old, fresh = tracker.runs
    assert (old["name"], fresh["name"]) == (
        "IPL average runs old 2015",
        "IPL average runs fresh 2015",
    )
    assert old["settings"]["trained_on"] == "2012-2015"
    assert fresh["settings"]["trained_on"] == "2 seasons before"
    assert old["numbers"].keys() == fresh["numbers"].keys()
    assert old["numbers"]["direction_after"] == pytest.approx(-30)
    assert list(old["by_season"]) == [2016, 2017, 2018, 2019, 2020]
    assert old["by_season"][2019]["direction"] == pytest.approx(-30)
    assert fresh["by_season"][2019]["direction"] == pytest.approx(-15)

import numpy as np
import pandas as pd
import pytest

from whyfail.domain.features import AVERAGES, add_averages


def innings(*rows):
    """Rows: league, day, venue, batting team, bowling team, total."""
    columns = ["league", "date", "venue", "batting_team", "bowling_team", "total"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(date=pd.to_datetime(table["date"]))


MATCHES = innings(
    ("IPL", "2020-01-01", "Hill", "Reds", "Blues", 100),
    ("IPL", "2020-01-02", "Hill", "Reds", "Greens", 200),
    ("IPL", "2020-01-02", "Lake", "Blues", "Reds", 180),
    ("IPL", "2020-01-03", "Hill", "Blues", "Greens", 150),
)


def test_averages_use_earlier_days_and_the_made_up_matches():
    result = add_averages(MATCHES, prior_matches=2)
    # Before the last day: the league average is (100 + 200 + 180) / 3 = 160.
    last = result.iloc[3]
    assert last["venue_average"] == pytest.approx((100 + 200 + 2 * 160) / 4)  # Hill: 2 matches
    assert last["batting_average"] == pytest.approx((180 + 2 * 160) / 3)  # Blues batted once
    assert last["bowling_average"] == pytest.approx((200 + 2 * 160) / 3)  # against Greens once


def test_matches_on_the_same_day_do_not_know_each_other():
    result = add_averages(MATCHES, prior_matches=2)
    assert result.loc[1, "venue_average"] == 100
    assert result.loc[2, "venue_average"] == 100  # a new ground starts with the league average


def test_the_first_day_has_no_average():
    assert add_averages(MATCHES, prior_matches=2).loc[0, list(AVERAGES)].isna().all()


def test_later_matches_and_the_order_of_the_rows_change_nothing():
    names = list(AVERAGES)
    normal = add_averages(MATCHES, prior_matches=2)
    changed = MATCHES.copy()
    changed.loc[3, "total"] = 999
    assert np.array_equal(normal[names], add_averages(changed, 2)[names], equal_nan=True)
    mixed = add_averages(MATCHES.iloc[[2, 0, 3, 1]], 2).sort_index()
    assert np.array_equal(normal[names], mixed[names], equal_nan=True)


def test_leagues_are_separate():
    other = innings(("BPL", "2020-01-02", "Hill", "Reds", "Blues", 50))
    both = pd.concat([MATCHES, other], ignore_index=True)
    result = add_averages(both, prior_matches=2)
    assert result.loc[3, "venue_average"] == pytest.approx((100 + 200 + 2 * 160) / 4)
    assert np.isnan(result.loc[4, "venue_average"])

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest
from fakes import make_balls, make_match

from whyfail.application.hand_check import describe_match, pick_matches
from whyfail.application.prepare_data import (
    KEPT,
    NO_RESULT,
    RAIN_RULE,
    SHORTENED,
    DataError,
    Names,
    prepare,
    season_averages,
    status,
)
from whyfail.domain.innings import state_after_10

NAMES = Names(teams={"IPL": {"Old Reds": "Reds"}}, venues={"IPL": {"Old Ground": "New Ground"}})

NO_NAME_IN_LAST_BALL = (*make_balls()[:-1], make_balls()[-1]._replace(batter=None))


def table(rows):
    columns = ["match", "over", "ball", "batter", "bowler", "runs", "extras", "legal", "wicket"]
    return pd.DataFrame(rows, columns=columns)


def test_the_state_uses_the_first_10_overs_only():
    balls = table(
        [
            ("m", 1, 1, "a", "x", 4, 0, True, False),
            ("m", 5, 1, "a", "x", 1, 1, False, False),  # a wide
            ("m", 6, 1, "a", "x", 6, 0, True, False),
            ("m", 10, 6, "a", "x", 0, 0, True, True),
            ("m", 11, 1, "b", "x", 6, 0, True, True),  # too late
        ]
    )
    state = state_after_10(balls).loc["m"]
    assert state.to_dict() == {
        "runs_10": 11,
        "wickets_10": 1,
        "runs_6_to_10": 6,
        "balls_10": 4,
        "legal_balls_10": 3,
    }


def test_a_normal_match_becomes_one_row():
    match = make_match(batting_team="Old Reds", balls=make_balls(wickets_at=[(3, 1), (15, 2)]))
    (row,) = prepare([match], NAMES).innings.to_dict("records")
    assert row == {
        "match": "m1",
        "league": "IPL",
        "season": 2020,
        "date": pd.Timestamp("2020-10-01"),
        "venue": "New Ground",
        "batting_team": "Reds",
        "bowling_team": "Blues",
        "runs_10": 60,
        "wickets_10": 1,
        "runs_6_to_10": 30,
        "balls_10": 60,
        "legal_balls_10": 60,
        "total": 120,
        "wickets": 2,
        "overs": 20,
    }


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, KEPT),
        ({"has_result": False, "target": None, "target_overs": None}, NO_RESULT),
        ({"rain_rule": True}, RAIN_RULE),
        ({"target_overs": 12}, SHORTENED),
        ({"target": None, "target_overs": None}, SHORTENED),
    ],
)
def test_only_normal_matches_are_kept(changes, expected):
    assert status(make_match(**changes)) == expected


def test_removed_matches_are_counted():
    matches = [make_match("a"), make_match("b", rain_rule=True), make_match("c", league="BPL")]
    data = prepare(matches, NAMES)
    assert data.innings["match"].tolist() == ["c", "a"]
    assert set(data.balls["match"]) == {"a", "c"}
    counts = data.counts.set_index("league")
    assert counts.loc["IPL"].to_dict() == {
        "found": 2,
        NO_RESULT: 0,
        RAIN_RULE: 1,
        SHORTENED: 0,
        KEPT: 1,
    }
    assert counts.loc["BPL", KEPT] == 1


def test_a_season_gets_the_year_of_its_last_match():
    matches = [
        make_match("a", season_name="2019/20", date=date(2019, 12, 11)),
        make_match("b", season_name="2019/20", date=date(2020, 1, 17)),
        make_match("c", season_name="2018/19", date=date(2019, 1, 5)),
    ]
    innings = prepare(matches, NAMES).innings.set_index("match")
    assert innings["season"].to_dict() == {"c": 2019, "a": 2020, "b": 2020}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target": 125}, "target minus 1"),
        ({"balls": make_balls(overs=18), "target": 109}, "ended too early"),
        ({"balls": make_balls(overs=21), "target": 127}, "more than 20 overs"),
        ({"balls": make_balls() + make_balls()[:1], "target": 122}, "a ball appears twice"),
        ({"bowling_team": "Reds"}, "against itself"),
        ({"balls": NO_NAME_IN_LAST_BALL}, "missing values"),
    ],
)
def test_wrong_data_stops_the_program(changes, message):
    with pytest.raises(DataError, match=message):
        prepare([make_match(**changes)], NAMES)


def test_an_innings_may_end_early_when_everybody_is_out():
    ten_wickets = [(over, 1) for over in range(1, 11)]
    match = make_match(balls=make_balls(overs=15, wickets_at=ten_wickets), target=91)
    assert prepare([match], NAMES).innings["total"].tolist() == [90]


def test_two_teams_of_one_season_cannot_get_the_same_name():
    matches = [make_match("a"), make_match("b", batting_team="Old Reds")]
    with pytest.raises(DataError, match="Old Reds and Reds both became Reds"):
        prepare(matches, NAMES)
    later = replace(matches[1], season_name="2021", date=date(2021, 4, 9))
    assert len(prepare([matches[0], later], NAMES).innings) == 2


def test_season_averages():
    matches = [make_match("a"), make_match("b", balls=make_balls(runs=2), target=241)]
    (row,) = season_averages(prepare(matches, NAMES).innings).to_dict("records")
    assert (row["matches"], row["average_total"], row["average_runs_10"]) == (2, 180.0, 90.0)


def test_matches_for_the_hand_check():
    data = prepare([make_match("a"), make_match("b")], NAMES)
    assert pick_matches(data.innings, 1, seed=1) == pick_matches(data.innings, 1, seed=1)
    text = describe_match(data.balls, data.innings, "a")
    assert "IPL 2020, 01 October 2020, New Ground" in text
    assert "total: 120/0" in text
    assert "best batter: bat0, 60 runs" in text

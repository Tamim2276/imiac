import re

import pytest
from fakes import make_matches

from whyfail.domain.hidden_names import BALL_COLUMNS, INNINGS_COLUMNS, hide_names

TEAMS = ["Reds", "Blues", "Greens", "Golds"]


@pytest.fixture
def innings():
    """12 matches between four teams at three grounds. The first 8 are part A."""
    table = make_matches({2020: 80}, matches=12).innings
    return table.assign(
        batting_team=[TEAMS[number % 4] for number in range(12)],
        bowling_team=[TEAMS[(number + 1) % 4] for number in range(12)],
        venue=[["Hill", "Lake", "City"][number % 3] for number in range(12)],
        period=["A"] * 8 + ["B"] * 4,
        predicted=150.0,
    )


@pytest.fixture
def balls():
    return make_matches({2020: 80}, matches=12).balls


def test_only_codes_and_allowed_columns_are_left(innings, balls):
    hidden = hide_names(innings, balls.assign(season=2020), seed=1)
    assert [list(table) for table in hidden] == [INNINGS_COLUMNS, BALL_COLUMNS]
    for table in hidden:
        for column in table.select_dtypes(exclude="number").drop(columns="legal", errors="ignore"):
            for value in set(table[column]) - {"A", "B", True, False}:
                assert re.fullmatch(r"(Match|Team|Venue|Player)_\d+", value), value


def test_the_same_name_always_gets_the_same_code(innings, balls):
    hidden, hidden_balls = hide_names(innings, balls, seed=1)
    for real, code in [("batting_team", "batting_team"), ("venue", "venue")]:
        pairs = set(zip(innings[real], hidden[code], strict=True))
        assert len(pairs) == innings[real].nunique() == hidden[code].nunique()
    # A team has one code, whether it bats or bowls.
    assert set(hidden["batting_team"]) == set(hidden["bowling_team"])
    players = set(balls["batter"]) | set(balls["bowler"])
    assert len(set(hidden_balls["batter"]) | set(hidden_balls["bowler"])) == len(players)


def test_nothing_else_changes(innings, balls):
    hidden, hidden_balls = hide_names(innings, balls, seed=1)
    for column in ["period", "runs_10", "wickets_10", "total", "predicted"]:
        assert hidden[column].tolist() == innings[column].tolist()
    for column in ["over", "ball", "runs", "extras", "legal", "wicket"]:
        assert hidden_balls[column].tolist() == balls[column].tolist()


def test_matches_are_numbered_in_their_order(innings, balls):
    hidden, hidden_balls = hide_names(innings, balls, seed=1)
    assert hidden["match"].tolist() == [f"Match_{number:02}" for number in range(1, 13)]
    assert hidden_balls["match"].drop_duplicates().tolist() == hidden["match"].tolist()


def test_every_seed_gives_other_codes(innings, balls):
    codes = [tuple(hide_names(innings, balls, seed)[0]["batting_team"][:4]) for seed in range(20)]
    assert len(set(codes)) > 10


def test_the_number_of_a_code_does_not_follow_the_alphabet(innings, balls):
    """With sorted names, Team_01 would always be the first team in the alphabet."""
    firsts = set()
    for seed in range(20):
        hidden, _ = hide_names(innings, balls, seed)
        firsts.add(innings["batting_team"][hidden["batting_team"] == "Team_01"].iloc[0])
    assert firsts == set(TEAMS)

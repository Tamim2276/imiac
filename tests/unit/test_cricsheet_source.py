"""Read a small made-up match that is written like a real Cricsheet file."""

import hashlib
import json
from datetime import date
from zipfile import ZipFile

import pytest

from whyfail.adapters.cricsheet_source import CricsheetSource, SourceError, read_match


def ball(batter="a", runs=0, wickets=(), **extras):
    content = {
        "batter": batter,
        "bowler": "x",
        "non_striker": "z",
        "runs": {
            "batter": runs,
            "extras": sum(extras.values()),
            "total": runs + sum(extras.values()),
        },
    }
    if extras:
        content["extras"] = extras
    if wickets:
        content["wickets"] = [{"kind": kind, "player_out": batter} for kind in wickets]
    return content


MATCH = {
    "info": {
        "season": 2009,
        "dates": ["2009-04-18"],
        "venue": "Newlands, Cape Town",
        "teams": ["Blues", "Reds"],
        "outcome": {"winner": "Blues", "by": {"runs": 3}},
    },
    "innings": [
        {
            "team": "Reds",
            "overs": [
                {
                    "over": 0,
                    "deliveries": [
                        ball(runs=4),
                        ball(wides=1),
                        ball(runs=1, noballs=1),
                        ball(legbyes=2),
                        ball(wickets=["bowled"]),
                    ],
                },
                {"over": 1, "deliveries": [ball("b", wickets=["retired hurt"])]},
            ],
        },
        {"team": "Blues", "target": {"overs": 20, "runs": 10}, "overs": []},
        {"team": "Blues", "super_over": True, "overs": []},
    ],
}


def test_a_match_is_read_correctly():
    match = read_match("IPL", "123", MATCH)
    assert (match.match, match.league, match.season_name) == ("123", "IPL", "2009")
    assert (match.date, match.venue) == (date(2009, 4, 18), "Newlands, Cape Town")
    assert (match.batting_team, match.bowling_team) == ("Reds", "Blues")
    assert (match.has_result, match.rain_rule) == (True, False)
    assert (match.target, match.target_overs) == (10, 20)

    assert [(b.over, b.ball) for b in match.balls] == [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 1),
    ]
    assert [b.runs for b in match.balls] == [4, 1, 2, 2, 0, 0]
    assert [b.extras for b in match.balls] == [0, 1, 1, 2, 0, 0]
    assert [b.legal for b in match.balls] == [True, False, False, True, True, True]
    # "Retired hurt" means that the batter was injured. It is not a wicket.
    assert [b.wicket for b in match.balls] == [False, False, False, False, True, False]


def test_rain_and_no_result():
    rain = {**MATCH, "info": {**MATCH["info"], "outcome": {"winner": "Blues", "method": "D/L"}}}
    assert read_match("IPL", "1", rain).rain_rule
    stopped = {
        "info": {**MATCH["info"], "outcome": {"result": "no result"}},
        "innings": MATCH["innings"][:1],
    }
    match = read_match("IPL", "1", stopped)
    assert (match.has_result, match.target, match.target_overs) == (False, None, None)


def make_zip(folder):
    path = folder / "ipl_json.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "about")
        archive.writestr("123.json", json.dumps(MATCH))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_matches_of_a_zip_file_are_read(tmp_path):
    path, sha256 = make_zip(tmp_path)
    assert [match.match for match in CricsheetSource("IPL", path, sha256).read()] == ["123"]


def test_another_file_or_no_file_stops_the_program(tmp_path):
    path, _ = make_zip(tmp_path)
    with pytest.raises(SourceError, match="not the file that we used"):
        list(CricsheetSource("IPL", path, "0" * 64).read())
    with pytest.raises(SourceError, match="missing"):
        list(CricsheetSource("IPL", tmp_path / "none.zip", "0" * 64).read())

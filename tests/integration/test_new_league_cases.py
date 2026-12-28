"""Check the cases of the second test (Big Bash and PSL) like the main cases."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.cricsheet_source import CricsheetSource
from whyfail.adapters.settings import (
    load_case_settings,
    load_new_league_settings,
    load_result_settings,
)
from whyfail.application.simple_answers import cricket_laws
from whyfail.domain.hidden_names import BALL_COLUMNS, INNINGS_COLUMNS
from whyfail.domain.measures import measure_matches

ROOT = Path(__file__).parents[2]
OWN = ROOT / "configs/new_leagues"
DATA = load_new_league_settings(OWN / "data.yaml")
SETTINGS = load_case_settings(OWN / "cases.yaml")
FOLDER = ROOT / SETTINGS.cases.folder
CODE = re.compile(r"(Match|Team|Venue|Player)_\d{2,3}")

pytestmark = pytest.mark.skipif(
    not (FOLDER / "truth.csv").exists(), reason="the cases are not on this computer"
)


@pytest.fixture(scope="module")
def truth():
    return CaseFiles(FOLDER).load_truth().set_index("case")


@pytest.fixture(scope="module")
def cases(truth):
    files = CaseFiles(FOLDER)
    return {case_id: files.load(case_id) for case_id in truth.index}


@pytest.fixture(scope="module")
def averages(cases):
    """For every case and part: the average of each measure."""
    rows = {}
    for case_id, case in cases.items():
        period = case.innings.set_index("match")["period"]
        found = measure_matches(case.innings, case.balls).groupby(period).mean()
        rows |= {(case_id, part): found.loc[part] for part in ("A", "B")}
    table = pd.DataFrame(rows).T
    return table.assign(not_out=table["batters_10"] - table["wickets_10"])


def test_the_rules_are_the_same_as_for_the_main_cases():
    main = load_case_settings(ROOT / "configs/cases.yaml")
    for name in ("seed", "rule_tolerance", "bugs"):
        assert getattr(SETTINGS, name) == getattr(main, name)
    assert SETTINGS.cases.normal_limit == main.cases.normal_limit
    assert SETTINGS.cases.rules == main.cases.rules
    assert not set(SETTINGS.old_models) & set(main.old_models)


def test_every_new_name_of_a_ground_is_used():
    for league, source in DATA.sources.items():
        matches = CricsheetSource(league, ROOT / source.file, source.sha256).read()
        venues = {match.venue for match in matches}
        assert set(DATA.venues[league]) | set(DATA.venues[league].values()) <= venues


def test_the_number_of_cases(truth):
    leagues = truth["season"].str[:3]
    assert truth.groupby(["cause", leagues]).size().to_dict() == {
        ("data_broke", "BBL"): 27,
        ("data_broke", "PSL"): 6,
        ("game_changed", "BBL"): 1,
        ("game_changed", "PSL"): 7,
    }
    assert truth["half"].nunique() == 18
    direction = truth.loc[truth["cause"] == "data_broke", "b_direction"]
    assert ((direction < 0).sum(), (direction > 0).sum()) == (27, 6)


def test_nothing_shows_where_a_case_comes_from(cases):
    for case_id, case in cases.items():
        assert list(case.innings) == INNINGS_COLUMNS, case_id
        assert list(case.balls) == BALL_COLUMNS, case_id
        for table, names in (
            (case.innings, ["match", "venue", "batting_team", "bowling_team"]),
            (case.balls, ["match", "batter", "bowler"]),
        ):
            texts = set(table[names].stack())
            assert all(CODE.fullmatch(text) for text in texts), case_id


def test_clean_data_follows_the_laws_of_cricket(averages, truth):
    """The limits are the ones of the main cases."""
    changed = truth.index[truth["cause"] == "game_changed"]
    table = averages.loc[
        [index for index in averages.index if index[1] == "A" or index[0] in changed]
    ]
    assert table["legal_balls_10"].between(59.9, 60.1).all()
    assert table["swaps_without_run_10"].max() < 0.03
    assert table["stays_after_wicket_10"].max() < 0.15
    assert table["not_out"].between(1.8, 2.1).all()


def test_every_bug_leaves_a_clear_clue(averages, truth):
    """The limits are the ones of the main cases.

    The clue of new_025 is weaker: 0.19 against at most 0.04 in clean data. No case is chosen by
    hand, so it stays.
    """
    part_b = averages.xs("B", level=1)
    for bug, own in truth[truth["bug"] != ""].groupby("bug"):
        table = part_b.loc[own.index]
        clue_is_clear = {
            "missing_balls": table["legal_balls_10"] < 58,
            "repeated_balls": table["legal_balls_10"] > 62,
            "lost_runs": table["swaps_without_run_10"] > 0.3,
            "repeated_wickets": (table["stays_after_wicket_10"] > 0.3) & (table["not_out"] < 1.6),
        }[bug]
        weak = {"new_025"} if bug == "repeated_wickets" else set()
        assert set(table.index[~clue_is_clear]) == weak, bug
    assert part_b.loc["new_025", "stays_after_wicket_10"] > 0.18
    assert averages.xs("A", level=1)["stays_after_wicket_10"].max() < 0.04


def test_only_the_right_action_works(truth):
    for case_id, row in truth.iterrows():
        wrong = "repair" if row["cause"] == "game_changed" else "retrain"
        assert row[f"{row['right_action']}_works"], case_id
        assert not row[f"{wrong}_works"], case_id


def test_where_the_final_totals_moved_too(cases, truth):
    """In these normal half-seasons, "both" is an understandable answer for broken data."""
    moved = set()
    for half, group in truth[truth["cause"] == "data_broke"].groupby("half"):
        low, high = _move_of_totals(cases[group.index[0]])
        if low > 0 or high < 0:
            moved.add(half)
    assert moved == set(load_result_settings(OWN / "results.yaml").moved_totals)


def test_a_program_that_knows_the_laws_cannot_solve_every_case(cases, truth):
    """4 of the 8 real changes are not clear when part B is compared with part A. In the main cases,
    it was 1 of 10. So "not sure" is an understandable answer here."""
    not_solved = {
        case_id
        for case_id, case in cases.items()
        if cricket_laws(case).cause != truth.cause[case_id]
    }
    assert not_solved == {"new_003", "new_004", "new_012", "new_025", "new_034"}
    assert all(cricket_laws(cases[case_id]).cause == "not_sure" for case_id in not_solved)


def _move_of_totals(case):
    """The 95% interval of the average total in part B minus part A, like for the main cases."""
    rng = np.random.default_rng(2027)
    a, b = (case.innings.query(f"period == '{part}'")["total"].to_numpy() for part in "AB")
    draws = [part[rng.integers(0, len(part), (10_000, len(part)))].mean(axis=1) for part in (a, b)]
    return np.percentile(draws[1] - draws[0], [2.5, 97.5])

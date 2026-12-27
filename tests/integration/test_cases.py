"""Check the frozen test cases in data/cases: nothing may tell an agent where a case comes from."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from whyfail.adapters.case_files import CaseFiles
from whyfail.adapters.settings import load_case_settings, load_data_settings
from whyfail.application.half_seasons import interval_of_direction
from whyfail.application.simple_answers import cricket_laws
from whyfail.domain.hidden_names import BALL_COLUMNS, INNINGS_COLUMNS
from whyfail.domain.measures import measure_matches

ROOT = Path(__file__).parents[2]
SETTINGS = load_case_settings(ROOT / "configs/cases.yaml")
FOLDER = ROOT / SETTINGS.cases.folder
CODE = re.compile(r"(Match|Team|Venue|Player)_\d{2,3}")

pytestmark = pytest.mark.skipif(
    not (FOLDER / "truth.csv").exists(), reason="the cases are not on this computer"
)


@pytest.fixture(scope="module")
def truth():
    return CaseFiles(FOLDER).load_truth().set_index("case")


@pytest.fixture(scope="module")
def main_truth(truth):
    return truth[truth.index.str.startswith("case_")]


@pytest.fixture(scope="module")
def made_up(truth):
    """The toy and the exam cases. Their change of the game is made up."""
    return truth[truth.index.str.startswith(("toy_", "exam_"))]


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


@pytest.fixture(scope="module")
def real_names():
    """Teams, grounds, players and leagues, with their old names too."""
    settings = load_data_settings(ROOT / "configs/data.yaml")
    innings = pd.read_parquet(ROOT / settings.processed_folder / "innings.parquet")
    balls = pd.read_parquet(ROOT / settings.processed_folder / "balls.parquet")
    names = {"IPL", "BPL"}
    for renames in (*settings.teams.values(), *settings.venues.values()):
        names |= set(renames) | set(renames.values())
    for table, columns in (
        (innings, ["batting_team", "bowling_team", "venue"]),
        (balls, ["batter", "bowler"]),
    ):
        names |= set(table[columns].stack())
    return names


def test_the_number_of_cases(truth, main_truth):
    assert main_truth["cause"].value_counts().to_dict() == {
        "data_broke": 65,
        "game_changed": 10,
        "both": 10,
    }
    for name, one in SETTINGS.cases.practice_sets.items():
        assert truth.index.str.startswith(f"{name}_").sum() == len(one.plans)
    assert len(truth) == 85 + 10 + 20 + 24
    assert len(list(FOLDER.iterdir())) == len(truth) + 1  # and the truth


def test_every_text_in_a_case_is_a_code(cases):
    """So there can be no team, ground, player, league or date."""
    for case_id, case in cases.items():
        assert list(case.innings) == INNINGS_COLUMNS, case_id
        assert list(case.balls) == BALL_COLUMNS, case_id
        assert set(case.innings["period"]) == {"A", "B"}
        texts = [
            *(case.innings[name] for name in ("match", "venue", "batting_team", "bowling_team")),
            *(case.balls[name] for name in ("match", "batter", "bowler")),
        ]
        for text in texts:
            assert all(CODE.fullmatch(value) for value in set(text)), (case_id, text.name)
        numbers = case.innings.drop(columns=["period", *(text.name for text in texts[:4])])
        assert all(pd.api.types.is_numeric_dtype(kind) for kind in numbers.dtypes)


def test_no_real_name_or_year_is_in_the_files(cases, real_names):
    """The files also have notes about the table. They must not say anything either."""
    assert len(real_names) > 900
    for path in FOLDER.glob("*/*.parquet"):
        content = path.read_bytes()
        found = [name for name in real_names if name.encode() in content and len(name) > 4]
        assert found == [], path
        notes = pq.read_schema(path).metadata
        assert not re.search(rb"(19|20)\d\d", b"".join([*notes.keys(), *notes.values()])), path


def test_clean_data_follows_the_laws_of_cricket(averages, truth):
    changed = truth.index[truth["cause"] == "game_changed"]
    clean = [index for index in averages.index if index[1] == "A" or index[0] in changed]
    table = averages.loc[clean]
    assert table["legal_balls_10"].between(59.9, 60.1).all()
    assert table["swaps_without_run_10"].max() < 0.03
    assert table["stays_after_wicket_10"].max() < 0.15
    assert table["not_out"].between(1.8, 2.1).all()


def test_every_bug_leaves_a_clear_clue(averages, truth):
    """Every case must be possible to solve from the data.

    The limits are far away from clean data (see the test above). For lost runs, it is 10 times
    as much: even if only 5% of the runs are lost, the clue is there.
    """
    part_b = averages.xs("B", level=1)
    for bug, cases in truth[truth["bug"] != ""].groupby("bug"):
        table = part_b.loc[cases.index]
        clue_is_clear = {
            "missing_balls": table["legal_balls_10"] < 58,
            "repeated_balls": table["legal_balls_10"] > 62,
            "lost_runs": table["swaps_without_run_10"] > 0.3,
            "repeated_wickets": (table["stays_after_wicket_10"] > 0.3) & (table["not_out"] < 1.6),
        }[bug]
        assert clue_is_clear.all(), (bug, table[~clue_is_clear])


def test_every_bug_looks_like_the_half_season_that_it_copies(main_truth):
    halves = pd.read_csv(ROOT / "results/tables/half_seasons.csv").set_index("half")
    copies = main_truth[main_truth["looks_like"] != ""]
    gap = copies["b_direction"] - halves.loc[copies["looks_like"], "direction"].to_numpy()
    assert gap.abs().max() <= SETTINGS.bugs.closest + 0.01


def test_every_toy_and_exam_case_has_a_visible_answer(cases, made_up):
    """A program that knows the three laws of cricket solves them. So a perfect agent can, too."""
    for case_id, row in made_up.iterrows():
        answer = cricket_laws(cases[case_id])
        found = (answer.cause, answer.faulty_part, answer.action)
        assert found == (row["cause"], row["faulty_part"], row["right_action"]), case_id


def test_a_clear_change_does_not_depend_on_the_seed(cases, truth, made_up):
    """The 95% interval uses random draws. With too few, luck decides when a limit is close to 0."""
    kinds = pd.read_csv(ROOT / "results/tables/half_seasons.csv").set_index("half")["kind"]
    real = truth.drop(index=made_up.index)
    halves = real.loc[real["cause"] == "game_changed", "half"]
    assert kinds[halves].value_counts().to_dict() == {"changed": 10, "unclear": 3}
    for case_id, half in halves.items():
        part_b = cases[case_id].innings.query("period == 'B'")
        errors = part_b["predicted"] - part_b["total"]
        for seed in range(5):
            low, high = interval_of_direction(errors, seed)
            assert (low > 0 or high < 0) == (kinds[half] == "changed"), (half, seed)


def test_where_the_final_totals_moved_too(cases, main_truth):
    """An agent sees the final totals of both parts, and they are always right.

    In 3 normal half-seasons they moved clearly, although the old model was still right. Then
    "both" is an understandable answer for the 11 bug cases. In 3 changed half-seasons, the
    totals did not move clearly. Day 10 must show the results with and without these cases.
    """
    kinds = pd.read_csv(ROOT / "results/tables/half_seasons.csv").set_index("half")["kind"]
    moved, not_moved = {}, {}
    for half, group in main_truth.groupby("half"):
        difference, low, high = _move_of_totals(cases[group.index[0]])
        halves = moved if low > 0 or high < 0 else not_moved
        halves.setdefault(kinds[half], {})[half] = round(difference, 1)
    assert moved["normal"] == {"BPL 2024 H2": 15.6, "IPL 2020 H1": 12.0, "IPL 2020 H2": -16.1}
    assert not_moved["changed"] == {"BPL 2026 H2": -11.7, "IPL 2021 H2": -12.8, "IPL 2022 H1": 8.5}
    assert (len(moved["changed"]), len(not_moved["normal"])) == (7, 14)
    bugs = main_truth[main_truth["cause"] == "data_broke"]
    assert bugs["half"].isin(moved["normal"]).sum() == 11


def _move_of_totals(case):
    """Average total in part B minus part A, with its 95% interval."""
    rng = np.random.default_rng(2027)
    a, b = (case.innings.query(f"period == '{part}'")["total"].to_numpy() for part in "AB")
    draws = [part[rng.integers(0, len(part), (10_000, len(part)))].mean(axis=1) for part in (a, b)]
    return b.mean() - a.mean(), *np.percentile(draws[1] - draws[0], [2.5, 97.5])


def test_where_a_famous_season_can_explain_the_alert(main_truth):
    """A famous season promises higher totals. This only explains predictions that are too low.

    If memory causes the trap, the famous label misleads in these 48 cases, and not in the other 17.
    """
    direction = main_truth.loc[main_truth["cause"] == "data_broke", "b_direction"]
    assert (direction < 0).sum() == 48
    assert (direction > 0).sum() == 17


def test_the_agent_sees_the_same_alert_as_we_do(cases, truth):
    for case_id, case in cases.items():
        errors = case.innings["predicted"] - case.innings["total"]
        direction = errors.groupby(case.innings["period"]).mean()
        assert direction["A"] == pytest.approx(truth.loc[case_id, "a_direction"], abs=0.06)
        assert direction["B"] == pytest.approx(truth.loc[case_id, "b_direction"], abs=0.06)


def test_the_right_action_works_and_a_wrong_one_does_not(truth):
    """The real practice cases are not here: their change is unclear, so retraining may not help."""
    sure = truth[~truth.index.str.startswith("practice_")]
    for case_id, row in sure.iterrows():
        assert row[f"{row['right_action']}_works"], case_id
        wrong = {
            "game_changed": ["repair"],
            "data_broke": ["retrain"],
            "both": ["retrain", "repair"],
        }
        assert not any(row[f"{action}_works"] for action in wrong[row["cause"]]), case_id


def test_practice_cases_use_other_half_seasons(truth, main_truth):
    practice = truth.drop(index=main_truth.index)
    assert not set(practice["half"]) & set(main_truth["half"])

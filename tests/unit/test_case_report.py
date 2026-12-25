import pandas as pd
import pytest
from fakes import FakeTracker

from whyfail.application.case_report import describe_cases, summarise_cases, track_cases
from whyfail.application.check_fix import FIXES

HALVES = pd.DataFrame({"kind": ["normal", "normal", "changed"]})
NOTHING_REJECTED = pd.DataFrame(columns=["half", "cause", "bug", "reason"])
REJECTED = pd.DataFrame(
    [("IPL 2017 H2", "data_broke", "repeated_wickets", "the bug cannot copy any real change")],
    columns=NOTHING_REJECTED.columns,
)


def row(case, cause, bug, season, works, alert_error=20.0):
    """One line of the truth. `works` names the fixes that work."""
    return {
        **{"case": case, "cause": cause, "bug": bug, "season": season, "size": 0.2},
        **{"b_error": alert_error, "b_direction": -10.0, "b_clean_error": 16.0},
        **{f"{fix}_error": 15.0 for fix in FIXES},
        **{f"{fix}_works": fix in works for fix in FIXES},
    }


@pytest.fixture
def truth():
    return pd.DataFrame(
        [
            row("case_001", "game_changed", "", "IPL 2024", ["retrain", "repair_then_retrain"]),
            row("case_002", "data_broke", "lost_runs", "IPL 2019", ["repair"], alert_error=18.0),
            row("case_003", "data_broke", "lost_runs", "BPL 2024", ["repair"], alert_error=22.0),
        ]
    )


def test_the_summary_has_one_row_for_each_cause_and_bug(truth):
    table = summarise_cases(truth).set_index("cause")
    assert table["cases"].to_dict() == {"data_broke": 2, "game_changed": 1}
    broken = table.loc["data_broke"]
    assert (broken["bug"], broken["ipl_cases"], broken["alert_error"]) == ("lost_runs", 1, 20.0)
    assert (broken["repair_works"], broken["retrain_works"]) == (2, 0)


def test_the_text_counts_cases_and_fixes_without_naming_a_case(truth):
    lines = describe_cases(HALVES, truth, REJECTED).splitlines()
    assert lines[0] == "Half-seasons: 1 changed, 2 normal, 0 unclear"
    assert "3 cases" in lines
    counts = {
        line.split()[0]: line.split()[1:] for line in lines if line.startswith(("data", "game"))
    }
    # BPL, IPL, all cases, and in how many cases each fix works
    assert counts["data_broke"] == ["1", "1", "2", "0", "2", "0"]
    assert counts["game_changed"] == ["0", "1", "1", "1", "0", "1"]
    assert "cannot copy any real change" in lines[-1]
    assert not any("case_0" in line for line in lines)


def test_nothing_rejected_is_a_short_line(truth):
    assert describe_cases(HALVES, truth, NOTHING_REJECTED).endswith("\n0 rejected")


def test_all_cases_are_one_run(truth):
    tracker = FakeTracker()
    track_cases(truth, REJECTED, seed=7, name="main cases", tracker=tracker)
    (run,) = tracker.runs
    assert (run["experiment"], run["name"]) == ("test-cases", "main cases")
    assert run["settings"] == {"seed": 7}
    assert run["numbers"]["cases"] == 3
    assert run["numbers"]["rejected"] == 1
    assert run["numbers"]["data_broke_cases"] == 2
    assert run["numbers"]["data_broke_alert_error"] == pytest.approx(20)

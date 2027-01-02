"""The tables and figures of the paper, with invented results."""

from pathlib import Path

import pandas as pd
import pytest

from whyfail.adapters.latex_tables import save_latex, to_latex
from whyfail.adapters.plots import draw_directions
from whyfail.adapters.result_plots import draw_right_causes
from whyfail.adapters.settings import load_paper_settings, load_result_settings
from whyfail.application import paper_tables
from whyfail.application.make_results import ResultSettings
from whyfail.application.paper_tables import EffectRow, PaperSettings

SETTINGS = PaperSettings(
    llms={"big": "Big", "small": "Small"},
    agents={"normal": "Old agent", "split": "New agent"},
    labels={"hidden": "hidden", "famous_wrong": "famous"},
    effects=(EffectRow("main", "New minus old", "new against old"),),
    after_the_results=ResultSettings(1, 10, (), ()),
    own_checks={"own": "Own checks"},
    faults={"scaled": "Runs times 10"},
    fault_agents={"split": "New"},
)


def answers(extra=()):
    rows = [
        {"llm": llm, "agent": agent, "label": label, "runs": 85, "right_cause": number}
        for number, (llm, agent, label) in enumerate(
            (llm, agent, label)
            for llm in ("big", "small")
            for agent in ("normal", "split")
            for label in ("hidden", "famous_wrong")
        )
    ]
    table = pd.DataFrame([*rows, *extra])
    counts = {"right_data_question": 9, "right_game_question": 8, "right_faulty_part": 7}
    counts |= {"fix_works": 6, "no_answer": 5, "data_broke_right": 4, "data_broke_runs": 65}
    counts |= {"game_changed_right": 3, "game_changed_runs": 10, "both_right": 2, "both_runs": 10}
    return table.assign(right_cause_percent=50.0, **counts)


def test_every_number_stands_under_its_own_llm_and_label():
    table = paper_tables.right_causes({"main": answers()}, SETTINGS)
    old, new = table.to_dict("records")
    assert old == {
        **{"Test": "main (85)", "Agent": "Old agent"},
        **{"Big|hidden": 0, "Big|famous": 1, "Small|hidden": 4, "Small|famous": 5},
    }
    assert (new["Big|hidden"], new["Small|famous"]) == (2, 7)


def test_programs_without_an_llm_and_other_labels_are_left_out():
    others = [
        {"llm": "no LLM", "agent": "fixed_rules", "label": "hidden", "runs": 85, "right_cause": 9},
        {"llm": "big", "agent": "normal", "label": "other", "runs": 30, "right_cause": 9},
    ]
    with_others = paper_tables.right_causes({"main": answers(others)}, SETTINGS)
    pd.testing.assert_frame_equal(
        with_others, paper_tables.right_causes({"main": answers()}, SETTINGS)
    )
    shares = paper_tables.shares_for_figure({"main": answers(others)}, SETTINGS)
    assert shares["llm"].tolist() == ["Big", "Big", "Small", "Small"]
    assert set(shares["agent"]) == {"Old agent", "New agent"}
    assert set(shares["test"]) == {"main (85)"}


def test_new_faults_stand_next_to_the_real_changes():
    def table(runs, first):
        pairs = [(llm, agent) for llm in ("big", "small") for agent in ("normal", "split", "own")]
        return pd.DataFrame(
            [
                {"llm": llm, "agent": agent, "right_cause": first + place, "runs": runs}
                for place, (llm, agent) in enumerate(pairs)
            ]
        )

    found = paper_tables.new_faults(table(40, 20), table(18, 10), SETTINGS)
    assert found["Agent"].tolist() == ["Old agent", "New agent", "Own checks"]
    assert found.iloc[2].tolist() == ["Own checks", 22, 12, 25, 15]
    assert list(found)[1:3] == ["Big|new faults /40", "Big|real changes /18"]
    with pytest.raises(ValueError, match="no results"):
        paper_tables.new_faults(table(40, 20).head(5), table(18, 10), SETTINGS)


def test_every_new_fault_has_its_own_row():
    row = {"bug": "scaled", "agent": "split", "runs": 7}
    rows = [{**row, "llm": "big", "right_cause": 0}, {**row, "llm": "small", "right_cause": 3}]
    found = paper_tables.new_fault_types(pd.DataFrame(rows), SETTINGS)
    assert found.to_dict("records") == [
        {"Fault": "Runs times 10", "n": 7, "Big|New": 0, "Small|New": 3}
    ]


def test_a_missing_result_is_an_error_and_not_a_gap():
    half = answers()[lambda table: table["llm"] == "big"]
    with pytest.raises(ValueError):
        paper_tables.right_causes({"main": half}, SETTINGS)
    with pytest.raises(ValueError):
        paper_tables.details(half, SETTINGS)


def test_the_details_say_how_many_cases_there_are():
    table = paper_tables.details(answers(), SETTINGS)
    assert table["LLM"].tolist() == ["Big", "Big", "Small", "Small"]
    assert table["Cause|data broke /65"].tolist() == [4] * 4
    assert table["Other|no answer /85"].tolist() == [5] * 4


def test_effects_show_the_change_and_its_interval():
    names = {"comparison": "new against old", "outcome": "right_cause"}
    rows = [
        {**names, "llm": "big", "change": 18.5, "low": -4.25, "high": 30.0},
        {**names, "llm": "small", "change": 0.0, "low": 0.0, "high": 0.0},
        {**names, "llm": "small", "outcome": "fix_works", "change": 9.0, "low": 9.0, "high": 9.0},
    ]
    table = paper_tables.effects({"main": pd.DataFrame(rows)}, SETTINGS.effects, SETTINGS)
    assert table.to_dict("records") == [
        {
            **{"Comparison": "New minus old", "Test": "main"},
            **{"Big": "18.5 [-4.2, 30.0]", "Small": "0.0 [0.0, 0.0]"},
        }
    ]


def test_wrong_answers_add_up_all_true_causes():
    row = {"llm": "big", "agent": "normal", "label": "hidden", "wrong": 3, "no_answer": 0}
    row |= {"did_not_look": 2, "saw_but_did_not_name": 1, "named_but_wrong": 0}
    table = pd.DataFrame([{**row, "truth": "both"}, {**row, "truth": "data_broke"}])
    found = paper_tables.wrong_answers(table, SETTINGS)
    assert found.iloc[0].tolist() == ["Big", "Old agent", 6, 0, 4, 2, 0]
    assert len(found) == 1


def test_case_groups_use_only_the_old_agent():
    row = {"label": "famous_wrong", "outcome": "right_cause", "runs": 65}
    row |= {"cases": "data broke", "effect": 5.0, "low": 1.0, "high": 9.0}
    rows = [{**row, "llm": llm, "agent": "normal"} for llm in ("big", "small")]
    rows.append({**row, "llm": "big", "agent": "split", "effect": 99.0})
    found = paper_tables.case_groups(pd.DataFrame(rows), SETTINGS).to_dict("records")
    assert found == [
        {
            **{"Cases": "data broke", "n": 65},
            **{"Big|famous": "5.0 [1.0, 9.0]", "Small|famous": "5.0 [1.0, 9.0]"},
        }
    ]


def test_latex_with_two_header_lines_and_a_name_that_repeats(tmp_path):
    table = pd.DataFrame(
        {"Test": ["main", "main", "a_b"], "Big|hidden": [1, 2, 3], "Big|famous": ["-1.5", "x", "&"]}
    )
    assert to_latex(table).splitlines() == [
        r"\begin{tabular}{@{}lrl@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Big} \\",
        r"\cmidrule(lr){2-3}",
        r"Test & hidden & famous \\",
        r"\midrule",
        r"main & 1 & $-$1.5 \\",
        r" & 2 & x \\",
        r"\addlinespace",
        r"a\_b & 3 & \& \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    assert b"\r" not in save_latex(tmp_path / "new/table.tex", table).read_bytes()


def test_a_simple_table_has_one_header_line():
    assert r"Name & n \\" in to_latex(pd.DataFrame({"Name": ["a", "b"], "n": [1, 2]}))


def test_the_figures_give_the_same_bytes_again(tmp_path):
    seasons = pd.DataFrame({"league": "IPL", "season": ["2022", "2023"]})
    for kind in ("old", "fresh"):
        seasons[f"{kind}_direction"] = [0.0, -8.0]
        seasons[f"{kind}_direction_low"] = [-3.0, -12.0]
        seasons[f"{kind}_direction_high"] = [3.0, -4.0]
    shares = paper_tables.shares_for_figure({"main": answers(), "new": answers()}, SETTINGS)
    names = list(SETTINGS.agents.values())
    draw = {
        "seasons": lambda path: draw_directions([seasons, seasons], 2023, path),
        "right": lambda path: draw_right_causes(shares, path, names),
    }
    for name, make in draw.items():
        first = make(tmp_path / f"{name}.pdf").read_bytes()
        assert make(tmp_path / f"{name}.pdf").read_bytes() == first


def test_the_real_settings_name_only_comparisons_that_exist():
    configs = Path(__file__).parents[2] / "configs"
    settings = load_paper_settings(configs / "paper.yaml")
    known = {
        "main": load_result_settings(configs / "results.yaml"),
        "second": load_result_settings(configs / "new_leagues/results.yaml"),
        "outside": load_result_settings(configs / "outside_results.yaml"),
        "later": load_result_settings(configs / "new_leagues/later_results.yaml"),
        "new_faults": load_result_settings(configs / "new_faults/results.yaml"),
        "after": settings.after_the_results,
    }
    for row in (*settings.effects, *settings.season_effects):
        assert row.comparison in {one.name for one in known[row.test].comparisons}
    assert "cricket_laws" not in settings.agents

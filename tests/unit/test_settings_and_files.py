import csv
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.result_files import save_json, save_table, update_table
from whyfail.adapters.settings import (
    KEY_NAME,
    PLACEHOLDER,
    MissingKeyError,
    load_agent_settings,
    load_case_settings,
    load_experiment_settings,
    load_label_settings,
    load_llm_settings,
    load_memory_quiz,
    load_quiz,
    load_score_model_settings,
    read_gemini_key,
)
from whyfail.application.agent_questions import AgentKind, Question, questions_for
from whyfail.application.memory_quiz import choose_seasons, season_scores
from whyfail.application.run_experiment import plan_runs
from whyfail.cli import CaseSet
from whyfail.domain.causes import Bug, Cause
from whyfail.domain.diagnosis import ClueReport
from whyfail.domain.labels import Label, LabelKind
from whyfail.domain.measures import MEANINGS

ROOT = Path(__file__).parents[2]


def test_the_real_configs_are_valid():
    settings = load_llm_settings(ROOT / "configs/llms.yaml")
    assert settings.local.context_tokens > 4096
    assert settings.local.temperature == settings.gemini.temperature == 0
    assert settings.local.seed == settings.gemini.seed
    quiz = load_quiz(ROOT / settings.check.quiz_file)
    assert len(quiz) == 10
    assert len({question.name for question in quiz}) == 10


def test_the_texts_for_the_llms_give_no_hint():
    """Only the label may name a season. How to recognise a bug is the work of the agent."""
    texts = asdict(load_agent_settings(ROOT / "configs/agent.yaml").texts)
    texts = {**texts.pop("parts"), **texts.pop("sessions"), **texts}
    questions = [
        Question("clue", ClueReport, checks=()),
        *(question for kind in AgentKind for question in questions_for(kind, [])),
    ]
    functions = [asdict(function) for question in questions for function in question.functions]
    everything = " ".join([*texts.values(), str(functions), *MEANINGS.values()])
    assert "T20 cricket" in everything
    names = r"\b(19|20)\d\d\b|\b(IPL|BPL|india\w*|bangladesh\w*|impact|substitute|covid)\b"
    assert not re.search(names, everything, re.IGNORECASE)
    clues = r"\blegal|\bswap|\bsix\b|\b6\b|\b60\b|change ends|new batter|laws?\b"
    assert not re.search(clues, " ".join([*texts.values(), *MEANINGS.values()]), re.IGNORECASE)


def test_every_question_has_its_instructions_and_its_limit():
    settings = load_agent_settings(ROOT / "configs/agent.yaml")
    questions = [question for kind in AgentKind for question in questions_for(kind, [])]
    names = {question.name for question in questions}
    assert set(settings.texts.sessions) == {*names, "clue"}
    assert set(settings.max_checks) == {one.name for one in questions if one.checks}
    assert settings.max_replies > max(settings.max_checks.values())


def test_the_model_is_chosen_without_the_seasons_of_the_drift_test():
    settings = load_score_model_settings(ROOT / "configs/score_model.yaml")
    assert max(settings.choice.seasons.test_seasons) < settings.drift.rule_change
    for name, value in settings.lightgbm.items():
        assert type(value) is type(settings.choice.lightgbm_values[name][0])
        assert value in settings.choice.lightgbm_values[name]


def test_the_pairs_use_every_bug_and_only_seasons_that_the_old_model_did_not_see():
    settings = load_case_settings(ROOT / "configs/cases.yaml")
    assert set(settings.bugs.largest_size) == set(Bug)
    assert len(settings.pairs) == 5
    assert {pair.bug for pair in settings.pairs} == set(Bug)
    for pair in settings.pairs:
        _, last = settings.old_models[pair.league]
        assert last < pair.normal < pair.changed


def test_the_cases_that_we_chose_by_hand():
    settings = load_case_settings(ROOT / "configs/cases.yaml").cases
    assert {plan.cause for plan in settings.both} == {Cause.BOTH}
    assert {plan.bug for plan in settings.both} == set(Bug)
    assert len({plan.half for plan in settings.both}) == len(settings.both) == 10
    main_halves = {plan.half for plan in settings.both}
    for one in settings.practice_sets.values():
        assert {plan.bug for plan in one.plans} == {None, *Bug}
        assert not {plan.half for plan in one.plans} & main_halves


def test_every_set_of_practice_cases_can_be_chosen_and_has_its_own_seed():
    settings = load_case_settings(ROOT / "configs/cases.yaml")
    sets = settings.cases.practice_sets
    assert [*sets, "main", "new_leagues", "new_faults"] == [case_set.value for case_set in CaseSet]
    assert CaseSet.NEW_LEAGUES.prefix == "new"
    assert CaseSet.MAIN.prefix == "case"
    assert len({settings.seed, *(one.seed for one in sets.values())}) == len(sets) + 1


def test_only_the_toy_and_exam_cases_have_a_made_up_change():
    sets = load_case_settings(ROOT / "configs/cases.yaml").cases.practice_sets
    assert not any(plan.size or plan.late_runs for plan in sets["practice"].plans)
    toy, exam = sets["toy"].plans, sets["exam"].plans
    assert (len(toy), len(exam)) == (20, 24)
    assert len({*toy, *exam}) == 44  # no exam case is a copy of a toy case
    for plan in (*toy, *exam):
        assert bool(plan.size) == (plan.cause is not Cause.GAME_CHANGED)
        assert bool(plan.late_runs) == (plan.cause is not Cause.DATA_BROKE)


def test_the_exam_has_as_many_cases_for_every_cause_and_every_bug():
    exam = load_case_settings(ROOT / "configs/cases.yaml").cases.practice_sets["exam"].plans
    assert Counter(plan.cause for plan in exam) == dict.fromkeys(
        (Cause.GAME_CHANGED, Cause.DATA_BROKE, Cause.BOTH), 8
    )
    assert Counter(plan.bug for plan in exam if plan.bug) == dict.fromkeys(Bug, 4)


def test_a_misspelled_setting_is_an_error(tmp_path):
    text = (ROOT / "configs/llms.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "llms.yaml"
    bad.write_text(text.replace("context_tokens", "contxt_tokens"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_llm_settings(bad)


@pytest.mark.parametrize("content", ["", f"{KEY_NAME}=", f"{KEY_NAME}={PLACEHOLDER}"])
def test_a_missing_key_gives_a_clear_message(tmp_path, monkeypatch, content):
    monkeypatch.delenv(KEY_NAME, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    with pytest.raises(MissingKeyError, match=KEY_NAME):
        read_gemini_key(env_file)


def test_the_key_is_read_from_the_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f'{KEY_NAME}=" abc "\n', encoding="utf-8")
    assert read_gemini_key(env_file) == "abc"


def test_the_example_file_has_no_real_key():
    assert (ROOT / ".env.example").read_text(encoding="utf-8").strip() == (
        f"{KEY_NAME}={PLACEHOLDER}"
    )


def test_json_names_work_on_windows(tmp_path):
    path = save_json(tmp_path / "new", "qwen3.5:9b", {"ok": True})
    assert path.name == "qwen3.5_9b.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


def test_a_table_keeps_one_row_for_each_key(tmp_path):
    path = tmp_path / "tables" / "t.csv"
    for model, score in [("a", 1), ("b", 2), ("a", 3)]:
        update_table(path, "model", {"model": model, "score": score})
    with path.open(encoding="utf-8") as file:
        assert list(csv.DictReader(file)) == [
            {"model": "b", "score": "2"},
            {"model": "a", "score": "3"},
        ]


def test_files_are_the_same_on_every_computer(tmp_path):
    """Windows normally adds a second character to every line end. DVC would see a new file."""
    save_table(tmp_path / "a.csv", pd.DataFrame({"x": [1, 2]}))
    update_table(tmp_path / "b.csv", "x", {"x": 1})
    save_json(tmp_path, "c", {"x": 1})
    assert [b"\r" in file.read_bytes() for file in tmp_path.iterdir()] == [False] * 3


def test_a_missing_table_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="uv run dvc repro"):
        ParquetStore(tmp_path).load("innings")


def test_the_plan_has_all_runs_of_the_main_experiment():
    """The numbers are also in `plan.md`. If this test fails, change them there too."""

    def find_label(case, kind):
        if kind in (LabelKind.HIDDEN, LabelKind.HIDDEN_OTHER_WORDS):
            return Label(kind)
        return Label(kind, "IPL 2023", "A fact." if "fact" in kind else None)

    settings = load_experiment_settings(ROOT / "configs/experiment.yaml")
    cases = [f"case_{number:03}" for number in range(1, 86)]
    plans = {llm: plan_runs(settings.steps, llm, cases, find_label) for llm in ("local", "gemini")}
    assert {llm: len(plan) for llm, plan in plans.items()} == {"local": 1735, "gemini": 2130}
    rounds = Counter((run.case, run.label.kind) for run in plans["gemini"] if run.agent == "normal")
    assert {rounds[case, kind] for case in cases for kind in ("hidden", "famous_wrong")} == {3}
    # The question of the study comes first: the old and the new agent, with and without a season.
    first = {(run.agent, run.label.kind) for run in plans["gemini"][:510]}
    assert first == {
        (agent, LabelKind(kind))
        for agent in (AgentKind.NORMAL, AgentKind.SPLIT)
        for kind in ("hidden", "famous_wrong", "quiet_wrong")
    }
    main = {(run.agent, run.label.kind) for run in plans["gemini"]}
    for agent in (AgentKind.NORMAL, AgentKind.SPLIT):
        assert {kind for one, kind in main if one is agent} >= {
            LabelKind.TRUE,
            LabelKind.FAMOUS_WRONG,
            LabelKind.QUIET_WRONG,
            LabelKind.HIDDEN,
        }
    assert AgentKind.SINGLE not in {agent for agent, _ in main}


def test_every_season_gets_the_same_quiz():
    quiz = load_memory_quiz(ROOT / "configs/memory_quiz.yaml")
    questions = quiz.make_questions()
    counted = Counter(question.season for question in questions if question.counts)
    assert counted == dict.fromkeys(quiz.seasons, 5)
    assert len(quiz.seasons) == 31
    for question in questions:
        assert question.season in question.question
        assert "{" not in question.question
        assert question.accepted or question.number or not question.counts
    # The first season of a league cannot be compared with an earlier one.
    compared = {
        question.season: question.number for question in questions if question.name == "change"
    }
    assert set(quiz.seasons) - set(compared) == {"IPL 2008", "BPL 2012"}
    assert compared["IPL 2023"] == pytest.approx(183.0 - (171.1 + 159.3) / 2, abs=0.06)


def test_the_right_averages_come_from_our_data():
    """Our data has only 17 of the 33 matches of BPL 2012, so its average comes from Wikipedia."""
    quiz = load_memory_quiz(ROOT / "configs/memory_quiz.yaml")
    table = pd.read_csv(ROOT / "results/tables/season_averages.csv")
    ours = {f"{row.league} {row.season}": row.average_total for row in table.itertuples()}
    assert set(ours) == set(quiz.seasons)
    different = {name for name, one in quiz.seasons.items() if one.average_total != ours[name]}
    assert different == {"BPL 2012"}


def test_the_wrong_labels_follow_our_rule():
    """Nobody chose these seasons by hand. The rule was fixed before the last questions."""
    rules = load_memory_quiz(ROOT / "configs/memory_quiz.yaml").rules
    answers = pd.read_csv(ROOT / "results/tables/memory_quiz.csv")
    famous, quiet = choose_seasons(season_scores(answers), rules)
    labels = load_label_settings(ROOT / "configs/labels.yaml")
    assert set(labels.famous) == set(famous)
    assert set(labels.quiet) == set(quiet)
    assert all(season in fact for season, fact in labels.facts.items())

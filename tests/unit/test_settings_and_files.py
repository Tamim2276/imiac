import csv
import json
import re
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
    load_llm_settings,
    load_quiz,
    load_score_model_settings,
    read_gemini_key,
)
from whyfail.application.agent_steps import FUNCTIONS
from whyfail.domain.causes import Bug, Cause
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
    functions = [asdict(function) for function in FUNCTIONS]
    everything = " ".join([*texts.values(), str(functions), *MEANINGS.values()])
    assert "T20 cricket" in everything
    names = r"\b(19|20)\d\d\b|\b(IPL|BPL|india\w*|bangladesh\w*|impact|substitute|covid)\b"
    assert not re.search(names, everything, re.IGNORECASE)
    clues = r"\blegal|\bswap|\bsix\b|\b6\b|\b60\b|change ends|new batter|laws?\b"
    assert not re.search(clues, " ".join([*texts.values(), *MEANINGS.values()]), re.IGNORECASE)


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
    assert len(settings.practice) == 10
    assert {plan.bug for plan in settings.practice} == {None, *Bug}
    assert not {plan.half for plan in settings.practice} & {plan.half for plan in settings.both}


def test_practice_cases_have_their_own_seed():
    settings = load_case_settings(ROOT / "configs/cases.yaml")
    assert settings.cases.practice_seed != settings.seed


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

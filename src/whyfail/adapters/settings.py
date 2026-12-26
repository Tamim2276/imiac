"""Read the config files and the Gemini key."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, TypeAdapter

from whyfail.application.agent_steps import AgentSettings
from whyfail.application.build_cases import CasePlan, CaseRules
from whyfail.application.choose_model import OldSeasons
from whyfail.application.match_bugs import BugSettings
from whyfail.application.measure_drift import DriftTest
from whyfail.application.memory_quiz import QuizQuestion
from whyfail.application.try_pairs import Pair

KEY_NAME = "GEMINI_API_KEY"
PLACEHOLDER = "put-your-key-here"


class MissingKeyError(Exception):
    """There is no Gemini key yet."""


class _Settings(BaseModel):
    """A wrong or misspelled name in a config file is an error, not a silent default."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LocalSettings(_Settings):
    model: str
    host: str
    temperature: float
    seed: int
    context_tokens: int
    max_output_tokens: int
    thinking: bool
    timeout_seconds: float


class GeminiSettings(_Settings):
    model: str
    api_version: str
    temperature: float
    seed: int
    timeout_seconds: float


class CheckSettings(_Settings):
    seed: int
    call_tests: int
    min_calls_passed: int
    min_quiz_right: int
    quiz_file: Path


class LLMSettings(_Settings):
    local: LocalSettings
    gemini: GeminiSettings
    check: CheckSettings


class SourceSettings(_Settings):
    file: Path
    sha256: str


class DataSettings(_Settings):
    """`teams` and `venues`: for each league, old name -> the name that we use."""

    sources: dict[str, SourceSettings]
    processed_folder: Path
    scorecard_link: str
    teams: dict[str, dict[str, str]]
    venues: dict[str, dict[str, str]]


class ChoiceSettings(_Settings):
    """`lightgbm_values`: for each setting, the values to try. All combinations are tried."""

    seasons: OldSeasons
    lightgbm_values: dict[str, list[int | float]]
    shuffles: int


class DriftSettings(_Settings):
    fresh_seasons: int
    rule_change: int
    tests: list[DriftTest]


class ScoreModelSettings(_Settings):
    prior_matches: int
    seed: int
    lightgbm: dict[str, int | float]
    choice: ChoiceSettings
    drift: DriftSettings


class BuildSettings(_Settings):
    """The rules for the test cases, and the cases that we choose by hand."""

    folder: Path
    normal_limit: float
    rules: CaseRules
    both: list[CasePlan]
    practice_seed: int
    practice: list[CasePlan]


class CaseSettings(_Settings):
    """`old_models`: for each league, the first and the last season that the model learns from."""

    seed: int
    old_models: dict[str, tuple[int, int]]
    rule_tolerance: float
    bugs: BugSettings
    pairs: list[Pair]
    cases: BuildSettings


def load_llm_settings(path: Path) -> LLMSettings:
    return LLMSettings.model_validate(_read_yaml(path))


def load_data_settings(path: Path) -> DataSettings:
    return DataSettings.model_validate(_read_yaml(path))


def load_score_model_settings(path: Path) -> ScoreModelSettings:
    return ScoreModelSettings.model_validate(_read_yaml(path))


def load_case_settings(path: Path) -> CaseSettings:
    return CaseSettings.model_validate(_read_yaml(path))


def load_agent_settings(path: Path) -> AgentSettings:
    """The limits and the texts of the agent."""
    return TypeAdapter(AgentSettings).validate_python(_read_yaml(path))


def load_quiz(path: Path) -> list[QuizQuestion]:
    entries = _read_yaml(path)
    return [
        QuizQuestion(
            name=entry["name"],
            season=entry["season"],
            question=entry["question"],
            accepted=tuple(tuple(str(option) for option in group) for group in entry["accepted"]),
        )
        for entry in entries
    ]


def _read_yaml(path: Path) -> Any:  # noqa: ANN401
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_gemini_key(env_file: Path) -> str:
    """Return the key. It must never be printed or saved."""
    key = dotenv_values(env_file).get(KEY_NAME) or os.environ.get(KEY_NAME) or ""
    if key.strip() in ("", PLACEHOLDER):
        raise MissingKeyError(f"Put your Gemini key in the file {env_file}: {KEY_NAME}=your_key")
    return key.strip()

"""Read the config files and the Gemini key."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from whyfail.application.memory_quiz import QuizQuestion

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


def load_llm_settings(path: Path) -> LLMSettings:
    return LLMSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_quiz(path: Path) -> list[QuizQuestion]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        QuizQuestion(
            name=entry["name"],
            season=entry["season"],
            question=entry["question"],
            accepted=tuple(tuple(str(option) for option in group) for group in entry["accepted"]),
        )
        for entry in entries
    ]


def read_gemini_key(env_file: Path) -> str:
    """Return the key. It must never be printed or saved."""
    key = dotenv_values(env_file).get(KEY_NAME) or os.environ.get(KEY_NAME) or ""
    if key.strip() in ("", PLACEHOLDER):
        raise MissingKeyError(f"Put your Gemini key in the file {env_file}: {KEY_NAME}=your_key")
    return key.strip()

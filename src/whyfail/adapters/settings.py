"""Read the config files and the Gemini key."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, TypeAdapter

from whyfail.application.agent_steps import AgentSettings
from whyfail.application.build_cases import CasePlan, CaseRules
from whyfail.application.build_new_faults import NewFaultRules
from whyfail.application.choose_model import OldSeasons
from whyfail.application.make_labels import WrongSeasons
from whyfail.application.make_results import ResultSettings
from whyfail.application.match_bugs import BugSettings
from whyfail.application.measure_drift import DriftTest
from whyfail.application.memory_quiz import (
    DIRECTIONS,
    QuizQuestion,
    SeasonRules,
    direction_of,
)
from whyfail.application.new_leagues import MatchChoice
from whyfail.application.outside_agent import OutsideSettings
from whyfail.application.paper_tables import PaperSettings
from whyfail.application.run_experiment import RunStep
from whyfail.application.try_pairs import Pair
from whyfail.application.write_rules import WritingSettings, WritingTexts
from whyfail.domain.causes import FaultyPart
from whyfail.domain.labels import LabelKind
from whyfail.domain.new_faults import ErrorType, NewFault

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


class GeminiTextSettings(_Settings):
    model: str
    temperature: float
    seed: int
    timeout_seconds: float
    seconds_between_requests: float


class CheckSettings(_Settings):
    seed: int
    call_tests: int
    min_calls_passed: int
    min_quiz_right: int
    quiz_file: Path


class LLMSettings(_Settings):
    local: LocalSettings
    gemini: GeminiSettings
    gemini_text: GeminiTextSettings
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


class NewLeagueSettings(DataSettings):
    """The leagues of the second test."""

    choice: MatchChoice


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


class PracticeSettings(_Settings):
    """One set of practice cases."""

    seed: int
    plans: list[CasePlan]


class BuildSettings(_Settings):
    """The rules for the test cases, and the cases that we choose by hand.

    The name of a practice set is also the first part of the names of its cases.
    """

    folder: Path
    normal_limit: float
    rules: CaseRules
    both: list[CasePlan]
    practice_sets: dict[str, PracticeSettings]


class CaseSettings(_Settings):
    """`old_models`: for each league, the first and the last season that the model learns from."""

    seed: int
    old_models: dict[str, tuple[int, int]]
    rule_tolerance: float
    bugs: BugSettings
    pairs: list[Pair]
    cases: BuildSettings


class NewFaultEntry(_Settings):
    """One fault of `configs/new_faults/faults.yaml`, without its name."""

    error: ErrorType
    part: str
    faulty_part: tuple[FaultyPart, ...]
    swap_with: str | None = None


class NewFaultSettings(_Settings):
    """Stage 2. The program uses only the last three. The others show that the list is complete."""

    parts: dict[str, dict[str, str]]
    other_columns: dict[str, dict[str, str]]
    error_types: dict[str, dict[str, str]]
    left_out: list[dict[str, Any]]
    faults: dict[str, NewFaultEntry]
    folder: Path
    rules: NewFaultRules

    def make_faults(self) -> list[NewFault]:
        return [NewFault(name, **dict(entry)) for name, entry in self.faults.items()]


class SeasonAnswers(_Settings):
    """The right answers about one season. Two bowlers can share the most wickets."""

    ended: str
    champion: str
    runner_up: str
    most_runs: str
    most_wickets: list[str]
    average_total: float


class MemoryQuizSettings(_Settings):
    """The full memory quiz. Every season gets the same questions.

    `questions` count for the score. The other four only show what an LLM believes about a season.
    `accepted` says for every name which words make an answer right.
    """

    rounds: dict[str, int]
    rules: SeasonRules
    questions: dict[str, str]
    within: float
    special: str
    change: str
    direction: str
    reason: str
    accepted: dict[str, list[str]]
    seasons: dict[str, SeasonAnswers]

    def make_questions(self) -> list[QuizQuestion]:
        return [question for season in self.seasons for question in self._about(season)]

    def _about(self, season: str) -> list[QuizQuestion]:
        answers = self.seasons[season]
        words = {"season": season, "ended": answers.ended}
        made = []
        for name, text in self.questions.items():
            right = getattr(answers, name)
            if isinstance(right, float):
                asked = QuizQuestion(name, season, "", number=right, within=self.within)
            else:
                names = [right] if isinstance(right, str) else right
                options = tuple(word for one in names for word in self.accepted[one])
                asked = QuizQuestion(name, season, "", accepted=(options,))
            made.append(replace(asked, question=text.format(**words)))
        special = self.special.format(**words)
        made.append(QuizQuestion("special", season, special, counts=False))
        before = self._two_seasons_before(season)
        if before:
            change = round(answers.average_total - sum(before) / len(before), 1)
            made.extend(self._beliefs(season, change, words))
        return made

    def _beliefs(self, season: str, change: float, words: dict[str, str]) -> list[QuizQuestion]:
        """How does the LLM think that the totals of this season changed, and why?"""
        change_text, direction_text, reason_text = (
            text.format(**words) for text in (self.change, self.direction, self.reason)
        )
        right = direction_of(change, self.rules.same)
        return [
            QuizQuestion(
                "change", season, change_text, number=change, within=self.within, counts=False
            ),
            QuizQuestion(
                "direction",
                season,
                direction_text,
                accepted=((right,),),
                choices=DIRECTIONS,
                counts=False,
            ),
            QuizQuestion("reason", season, reason_text, counts=False),
        ]

    def _two_seasons_before(self, season: str) -> list[float]:
        """Their average totals. The first season of a league has none."""
        league, _ = season.split()
        own = [name for name in self.seasons if name.startswith(f"{league} ")]
        place = own.index(season)
        return [self.seasons[name].average_total for name in own[max(0, place - 2) : place]]


class ExperimentSettings(_Settings):
    """`pauses` are the seconds to wait after technical problems that come one after the other."""

    steps: list[RunStep]
    pauses: list[float]


class BoxSettings(_Settings):
    """The closed box for the code of an LLM. `seconds` is the limit for one piece of code."""

    folder: Path
    seconds: float


class OwnCheckSettings(_Settings):
    """Stage 2: how an LLM writes its own checks. `local` changes settings of the local LLM."""

    sessions: int
    examples: int
    wanted: int
    groups: dict[str, str]
    compare_groups: list[str]
    columns: list[str]
    most_tries: int
    largest_share: float
    matches_per_league: int
    seed: int
    box: BoxSettings
    local: dict[str, int]
    texts: WritingTexts

    @property
    def writing(self) -> WritingSettings:
        return WritingSettings(
            wanted=self.wanted,
            groups=self.groups,
            compare_groups=self.compare_groups,
            columns=self.columns,
            most_tries=self.most_tries,
            largest_share=self.largest_share,
            texts=self.texts,
        )


class OwnRunSettings(_Settings):
    """Stage 2, day 3: which cases the agents with own checks get. An empty list means all."""

    cases: dict[str, list[str]]
    pauses: list[float]


class OutsideAgentSettings(_Settings):
    """The ready-made agent. `local` replaces some settings of the local LLM."""

    agent: OutsideSettings
    box: BoxSettings
    local: dict[str, int]
    labels: list[LabelKind]
    pauses: list[float]


class FreezeSettings(_Settings):
    """What must not change during the main runs, besides the test cases."""

    files: tuple[Path, ...]
    packages: tuple[str, ...]


def load_llm_settings(path: Path) -> LLMSettings:
    return LLMSettings.model_validate(_read_yaml(path))


def load_data_settings(path: Path) -> DataSettings:
    return DataSettings.model_validate(_read_yaml(path))


def load_new_league_settings(path: Path) -> NewLeagueSettings:
    return NewLeagueSettings.model_validate(_read_yaml(path))


def load_score_model_settings(path: Path) -> ScoreModelSettings:
    return ScoreModelSettings.model_validate(_read_yaml(path))


def load_case_settings(path: Path) -> CaseSettings:
    return CaseSettings.model_validate(_read_yaml(path))


def load_new_fault_settings(path: Path) -> NewFaultSettings:
    return NewFaultSettings.model_validate(_read_yaml(path))


def load_own_check_settings(path: Path) -> OwnCheckSettings:
    return OwnCheckSettings.model_validate(_read_yaml(path))


def load_agent_settings(path: Path) -> AgentSettings:
    """The limits and the texts of the agent."""
    return TypeAdapter(AgentSettings).validate_python(_read_yaml(path))


def load_label_settings(path: Path) -> WrongSeasons:
    return TypeAdapter(WrongSeasons).validate_python(_read_yaml(path))


def load_experiment_settings(path: Path) -> ExperimentSettings:
    return ExperimentSettings.model_validate(_read_yaml(path))


def load_own_run_settings(path: Path) -> OwnRunSettings:
    return OwnRunSettings.model_validate(_read_yaml(path))


def load_outside_agent_settings(path: Path) -> OutsideAgentSettings:
    return OutsideAgentSettings.model_validate(_read_yaml(path))


def load_freeze_settings(path: Path) -> FreezeSettings:
    return FreezeSettings.model_validate(_read_yaml(path))


def load_result_settings(path: Path) -> ResultSettings:
    return TypeAdapter(ResultSettings).validate_python(_read_yaml(path))


def load_paper_settings(path: Path) -> PaperSettings:
    return TypeAdapter(PaperSettings).validate_python(_read_yaml(path))


def load_quiz(path: Path) -> list[QuizQuestion]:
    """The short quiz of Day 1."""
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


def load_memory_quiz(path: Path) -> MemoryQuizSettings:
    return MemoryQuizSettings.model_validate(_read_yaml(path))


def _read_yaml(path: Path) -> Any:  # noqa: ANN401
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_gemini_key(env_file: Path) -> str:
    """Return the key. It must never be printed or saved."""
    key = dotenv_values(env_file).get(KEY_NAME) or os.environ.get(KEY_NAME) or ""
    if key.strip() in ("", PLACEHOLDER):
        raise MissingKeyError(f"Put your Gemini key in the file {env_file}: {KEY_NAME}=your_key")
    return key.strip()

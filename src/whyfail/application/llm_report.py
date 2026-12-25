"""What the Day 1 test found out about one LLM."""

from __future__ import annotations

from dataclasses import dataclass

from whyfail.application.check_llm import CallTestResult
from whyfail.application.memory_quiz import QuizResult
from whyfail.application.ports import RunStats


@dataclass(frozen=True)
class LLMReport:
    """`gpu_share` is the part of the model on the GPU (0 to 1). Only a local LLM has one."""

    model: str
    calls: tuple[CallTestResult, ...]
    quiz: tuple[QuizResult, ...]
    gpu_share: float | None = None

    @property
    def calls_passed(self) -> int:
        return sum(result.passed for result in self.calls)

    @property
    def quiz_right(self) -> int:
        return sum(result.right for result in self.quiz)

    @property
    def stats(self) -> RunStats:
        return sum((result.stats for result in (*self.calls, *self.quiz)), RunStats())

    def summary(self) -> dict[str, str | int | float]:
        """One row for the results table."""
        stats = self.stats
        return {
            "model": self.model,
            "calls_passed": self.calls_passed,
            "calls_total": len(self.calls),
            "quiz_right": self.quiz_right,
            "quiz_total": len(self.quiz),
            "gpu_percent": "" if self.gpu_share is None else round(100 * self.gpu_share),
            "seconds_per_reply": round(stats.seconds / max(stats.replies, 1), 2),
            "replies": stats.replies,
            # Gemini reports tokens only at the end of a turn, and we close sessions earlier.
            "input_tokens": stats.input_tokens or "",
            "output_tokens": stats.output_tokens or "",
        }

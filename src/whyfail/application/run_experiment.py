"""Run an agent on many cases, and save every run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from whyfail.application.agent_run import Agent, as_record
from whyfail.application.ports import RunLog
from whyfail.domain.cases import Case
from whyfail.domain.labels import Label


def setup_name(*parts: object) -> str:
    """A short code for prompts and settings. If one word changes, the code changes too."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def run_cases(
    agent: Agent, cases: Iterable[Case], label: Label, log: RunLog, setup: str
) -> Iterator[dict[str, Any]]:
    """Investigate one case after the other. Every run is saved before the next one starts."""
    for case in cases:
        record = {"setup": setup, **as_record(agent.investigate(case, label))}
        log.add(record)
        yield record


def summarise_runs(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """What the runs cost, and how many gave an answer. This does not need the truth."""
    count = len(records)
    checks = sum(call["number"] is not None for one in records for call in one["calls"])
    return {
        "runs": count,
        "answered": sum(one["answer"] is not None for one in records),
        "failed": sum(bool(one["error"]) for one in records),
        "checks_per_run": round(checks / count, 2),
        **{
            f"{name}_per_run": round(sum(one[name] for one in records) / count, 2)
            for name in ("replies", "input_tokens", "output_tokens", "seconds")
        },
    }

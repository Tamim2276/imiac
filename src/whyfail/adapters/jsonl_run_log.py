"""The evidence log: one line of JSON for every agent run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any


class JsonlRunLog:
    """One file for each LLM, so two LLMs can work at the same time."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def add(self, record: Mapping[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = {"saved_at": datetime.now().astimezone().isoformat(timespec="seconds"), **record}
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        # Not `splitlines()`: it also cuts at rare characters that an LLM may write in a sentence.
        lines = self._path.read_text(encoding="utf-8").split("\n")
        return [json.loads(line) for line in lines if line.strip()]

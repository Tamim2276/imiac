"""The evidence log: one line of JSON for every agent run."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any


class JsonlRunLog:
    """One file for each LLM, so two LLMs can work at the same time.

    If the computer stops in the middle of a line, this half line does not count. So the run is not
    finished, and it is done again.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def add(self, record: Mapping[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = {"saved_at": datetime.now().astimezone().isoformat(timespec="seconds"), **record}
        start = "" if self._ends_with_a_full_line() else "\n"
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(start + json.dumps(line, ensure_ascii=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        # Not `splitlines()`: it also cuts at rare characters that an LLM may write in a sentence.
        lines = self._path.read_bytes().split(b"\n")
        records = (_read_line(line) for line in lines if line.strip())
        return [record for record in records if record is not None]

    def _ends_with_a_full_line(self) -> bool:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return True
        with self._path.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            return file.read() == b"\n"


def _read_line(line: bytes) -> dict[str, Any] | None:
    try:
        return json.loads(line.decode("utf-8"))
    except ValueError:  # half a line, or half a letter at its end
        return None

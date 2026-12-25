"""Save results as JSON (all details) and CSV (tables for the paper)."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def save_json(folder: Path, name: str, content: Any) -> Path:  # noqa: ANN401
    """Save one file. Characters that Windows does not allow in names become `_`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}.json"
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def update_table(path: Path, key: str, row: Mapping[str, Any]) -> None:
    """Add a row to a CSV table, or replace the old row with the same key."""
    rows: list[Mapping[str, Any]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            rows = [old for old in csv.DictReader(file) if old[key] != str(row[key])]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row), extrasaction="ignore")
        writer.writeheader()
        writer.writerows([*rows, row])

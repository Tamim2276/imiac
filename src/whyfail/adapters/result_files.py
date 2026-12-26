"""Save results as JSON (all details) and CSV (tables for the paper).

Line endings are the same on every computer, so the same results always give the same file.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd


def file_name(name: str) -> str:
    """Characters that Windows does not allow in file names become `_`."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def save_json(folder: Path, name: str, content: Any) -> Path:  # noqa: ANN401
    """Save one file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{file_name(name)}.json"
    text = json.dumps(content, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def save_table(path: Path, table: pd.DataFrame) -> None:
    """Save a whole table as CSV. An old file is replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")


def update_table(path: Path, key: str, row: Mapping[str, Any]) -> None:
    """Add a row to a CSV table, or replace the old row with the same key."""
    rows: list[Mapping[str, Any]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            rows = [old for old in csv.DictReader(file) if old[key] != str(row[key])]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(row), extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows([*rows, row])

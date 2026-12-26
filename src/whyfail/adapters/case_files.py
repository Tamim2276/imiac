"""The test cases on disk: one folder for each case, and one file with all the answers.

data/cases/case_001/innings.parquet
data/cases/case_001/balls.parquet
data/cases/truth.csv                 no agent may ever read this
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from whyfail.adapters.parquet_store import ParquetStore
from whyfail.adapters.result_files import save_table
from whyfail.domain.cases import Case


class CasesExistError(Exception):
    """Old cases must not be mixed with new ones."""


class CaseFiles:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._truth_file = folder / "truth.csv"

    def require_empty(self) -> None:
        """Stop if there are cases already."""
        if self._folder.exists() and any(self._folder.iterdir()):
            raise CasesExistError(
                f"there are already cases in {self._folder}."
                " `uv run dvc repro` removes them and builds new ones"
            )

    def save(self, cases: Iterable[Case], truth: pd.DataFrame) -> None:
        self.require_empty()
        for case in cases:
            store = ParquetStore(self._folder / case.case_id)
            store.save("innings", case.innings)
            store.save("balls", case.balls)
        save_table(self._truth_file, truth)

    def names(self, prefix: str) -> list[str]:
        """The names of all cases that start with this text. This does not open the truth."""
        return sorted(path.name for path in self._folder.glob(f"{prefix}_*") if path.is_dir())

    def load(self, case_id: str) -> Case:
        store = ParquetStore(self._folder / case_id)
        return Case(case_id, store.load("innings"), store.load("balls"))

    def load_truth(self) -> pd.DataFrame:
        """For building, testing and scoring only."""
        return pd.read_csv(self._truth_file, keep_default_na=False)

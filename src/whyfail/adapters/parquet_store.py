"""Keep tables as Parquet files: small, fast, and with exact column types."""

from pathlib import Path

import pandas as pd


class ParquetStore:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def save(self, name: str, table: pd.DataFrame) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(self._folder / f"{name}.parquet", index=False)

    def load(self, name: str) -> pd.DataFrame:
        path = self._folder / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Build it with: uv run dvc repro")
        return pd.read_parquet(path)

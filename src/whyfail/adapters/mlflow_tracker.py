"""Keep a record of every run in MLflow.

The records are in one database file. The files of each run are copied to a folder next to it.
To see them, run `uv run mlflow ui` and open http://127.0.0.1:5000 in a browser.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path


class MlflowTracker:
    def __init__(self, database: Path, files_folder: Path) -> None:
        self._database = database.resolve()
        self._files_folder = files_folder.resolve()

    def log_run(
        self,
        experiment: str,
        name: str,
        settings: Mapping[str, object],
        numbers: Mapping[str, float],
        files: Sequence[Path] = (),
        by_season: Mapping[int, Mapping[str, float]] | None = None,
    ) -> None:
        # MLflow reads these when it is imported: send no usage reports, print no hints.
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "true")
        import mlflow  # it needs two seconds, so only import it when there is a run to save

        mlflow.set_tracking_uri(f"sqlite:///{self._database.as_posix()}")
        if mlflow.get_experiment_by_name(experiment) is None:
            folder = self._files_folder / experiment
            mlflow.create_experiment(experiment, artifact_location=folder.as_uri())
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=name):
            mlflow.log_params(dict(settings))
            mlflow.log_metrics(dict(numbers))
            for season, values in (by_season or {}).items():
                mlflow.log_metrics(dict(values), step=season)
            for file in files:
                mlflow.log_artifact(str(file))

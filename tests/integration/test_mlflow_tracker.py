"""Save runs with the real MLflow, in a temporary folder."""

from whyfail.adapters.mlflow_tracker import MlflowTracker


def test_runs_can_be_found_and_compared_later(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("details", encoding="utf-8")
    tracker = MlflowTracker(tmp_path / "mlflow.db", tmp_path / "files")
    tracker.log_run("demo", "first", {"seed": 1}, {"right": 4}, [note])
    tracker.log_run("demo", "second", {"seed": 2}, {"right": 10})

    import mlflow  # only now, because the tracker first turns off the usage reports

    runs = mlflow.search_runs(experiment_names=["demo"], order_by=["metrics.right DESC"])
    assert runs["tags.mlflow.runName"].tolist() == ["second", "first"]
    assert runs["params.seed"].tolist() == ["2", "1"]
    assert runs["metrics.right"].tolist() == [10, 4]
    (copy,) = (tmp_path / "files").rglob("note.txt")
    assert copy.read_text(encoding="utf-8") == "details"

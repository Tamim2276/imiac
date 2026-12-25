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


def test_numbers_by_season_become_a_line(tmp_path):
    tracker = MlflowTracker(tmp_path / "mlflow.db", tmp_path / "files")
    by_season = {2020: {"average_error": 15.5}, 2021: {"average_error": 19.5}}
    tracker.log_run("demo", "old", {}, {"overall": 17.5}, by_season=by_season)

    import mlflow

    run_id = mlflow.search_runs(experiment_names=["demo"])["run_id"].iloc[0]
    history = mlflow.MlflowClient().get_metric_history(run_id, "average_error")
    assert [(point.step, point.value) for point in history] == [(2020, 15.5), (2021, 19.5)]

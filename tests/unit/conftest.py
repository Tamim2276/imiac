"""Shared set-up for the command tests: config files and records in a temporary folder."""

import pytest
import yaml
from fakes import FakeTracker

from whyfail import cli


@pytest.fixture
def tracker(monkeypatch):
    fake = FakeTracker()
    monkeypatch.setattr(cli, "MlflowTracker", lambda database, files_folder: fake)
    return fake


@pytest.fixture
def write_config(tmp_path, monkeypatch):
    """`write_config("DATA_CONFIG", settings)` saves a file, and the commands read it."""

    def write(constant, settings):
        path = tmp_path / f"{constant.lower()}.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        monkeypatch.setattr(cli, constant, path)

    return write


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A temporary folder for tables and figures."""
    monkeypatch.setattr(cli, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(cli, "FIGURES", tmp_path / "figures")
    return tmp_path


@pytest.fixture
def data_config(tmp_path, write_config):
    """The clean tables are in a temporary folder. Returns this folder."""
    folder = tmp_path / "processed"
    write_config(
        "DATA_CONFIG",
        {
            "sources": {"IPL": {"file": "not-used.zip", "sha256": "0"}},
            "processed_folder": str(folder),
            "scorecard_link": "https://example.org/{match}",
            "teams": {"IPL": {"Reds": "New Reds"}},
            "venues": {"IPL": {}},
        },
    )
    return folder

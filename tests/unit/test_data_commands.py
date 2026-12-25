"""Test the data commands from start to end, with made-up matches and temporary folders."""

import pytest
import yaml
from fakes import make_match
from typer.testing import CliRunner

from whyfail import cli

MATCHES = [make_match("a"), make_match("b", rain_rule=True)]


@pytest.fixture
def matches():
    """The matches in the fake source. A test may change this list."""
    return list(MATCHES)


@pytest.fixture
def run(tmp_path, monkeypatch, matches):
    class FakeSource:
        def __init__(self, league, file, sha256):
            pass

        def read(self):
            return matches

    config = {
        "sources": {"IPL": {"file": "not-used.zip", "sha256": "0"}},
        "processed_folder": str(tmp_path / "processed"),
        "scorecard_link": "https://example.org/{match}",
        "teams": {"IPL": {"Reds": "New Reds"}},
        "venues": {"IPL": {}},
    }
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(cli, "DATA_CONFIG", tmp_path / "data.yaml")
    monkeypatch.setattr(cli, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(cli, "CricsheetSource", FakeSource)
    return lambda *options: CliRunner().invoke(cli.app, options)


def test_prepare_data_saves_all_tables(run, tmp_path):
    result = run("prepare-data")
    assert result.exit_code == 0, result.output
    assert "Saved 1 innings and 120 balls" in result.output
    assert sorted(file.name for file in tmp_path.glob("*/*")) == [
        "balls.parquet",
        "innings.parquet",
        "matches_kept.csv",
        "season_averages.csv",
    ]


def test_wrong_data_gives_a_message_and_saves_nothing(run, matches, tmp_path):
    matches.append(make_match("c", target=999))
    result = run("prepare-data")
    assert result.exit_code == 1
    assert "Stopped: the total is not the target minus 1: c" in result.output
    assert not list(tmp_path.glob("*/*"))


def test_sample_matches_shows_saved_matches(run):
    run("prepare-data")
    result = run("sample-matches", "--count", "1")
    assert result.exit_code == 0, result.output
    assert "1. IPL 2020, 01 October 2020, Old Ground" in result.output
    assert "New Reds batted first against Blues" in result.output
    assert "scorecard: https://example.org/a" in result.output

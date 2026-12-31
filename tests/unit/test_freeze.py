"""Test the freeze: the main cases run only with exactly the saved setup."""

import json

import pytest
from fakes import call
from typer.testing import CliRunner

from whyfail import cli
from whyfail.adapters.fingerprints import fingerprint, fingerprint_of_folder, package_versions
from whyfail.adapters.settings import load_freeze_settings
from whyfail.application.freeze import find_changes

ANSWER = {"reason": "", "cause": "data_broke", "faulty_part": "runs", "action": "repair"}
RUN = [
    [call("compare_periods", measure="runs_10"), call("submit_answer", **ANSWER, evidence=[1])],
    [call("guess_season", season="IPL 2020")],
]
MAIN_RUN = ("run", "--cases", "main", "--agent", "normal", "--llm")


def run(*arguments):
    return CliRunner().invoke(cli.app, arguments)


@pytest.fixture
def frozen_file(folder, write_config):
    (folder / "notes.txt").write_text("first", encoding="utf-8")
    write_config("FREEZE_CONFIG", {"files": [str(folder / "notes.txt")], "packages": ["pandas"]})
    return folder / "tables/frozen_setup.json"


def test_only_the_parts_that_are_there_now_are_compared():
    frozen = {"files": {"a": 1, "b": 2}, "ollama": "0.1", "frozen_at": "today"}
    assert find_changes(frozen, {"files": {"a": 1, "b": 2}}) == []
    assert find_changes(frozen, {"files": {"a": 1, "c": 3}, "ollama": "0.2"}) == [
        "files > b: 2 -> nothing",
        "files > c: nothing -> 3",
        "ollama: 0.1 -> 0.2",
    ]
    assert find_changes({}, {"files": {"a": 1}}) == ["files > a: nothing -> 1"]


def test_only_the_order_of_the_ollama_settings_may_change():
    def changes(before, now):
        return find_changes({"ollama": {"parameters": before}}, {"ollama": {"parameters": now}})

    assert changes("top_k 20 top_p 0.95", "top_p 0.95 top_k 20") == []
    assert len(changes("top_k 20 top_p 0.95", "top_p 20 top_k 0.95")) == 1
    assert len(changes("top_k 20 top_p 0.95", "top_p 0.95 top_k 40")) == 1
    assert len(changes("top_k 20 top_p 0.95", "top_k 20")) == 1
    assert len(changes("top_k 20", "")) == 1


def test_line_endings_do_not_change_the_fingerprint_but_words_do(tmp_path):
    codes = []
    for text in (b"a\nb\n", b"a\r\nb\r\n", b"a\nc\n"):
        (tmp_path / "file").write_bytes(text)
        codes.append(fingerprint(tmp_path / "file"))
    assert codes[0] == codes[1] != codes[2]


def test_a_new_name_changes_the_fingerprint_of_a_folder(tmp_path):
    (tmp_path / "inside").mkdir()
    (tmp_path / "inside/a").write_text("1", encoding="utf-8")
    first = fingerprint_of_folder(tmp_path)
    assert fingerprint_of_folder(tmp_path) == first
    (tmp_path / "inside/a").rename(tmp_path / "inside/b")
    assert fingerprint_of_folder(tmp_path) != first


def test_package_versions():
    assert set(package_versions(["pandas"])) == {"python", "pandas"}


def test_every_frozen_file_of_the_project_exists():
    settings = load_freeze_settings(cli.FREEZE_CONFIG)
    code = [path for path in settings.files if path.parts[0] in ("src", "configs")]
    assert len(code) > 10
    assert all(path.exists() for path in code)


@pytest.mark.parametrize("command", [MAIN_RUN, ("run-all", "--cases", "main", "--llm")])
def test_the_main_cases_are_locked_before_the_freeze(frozen_file, llms, command):
    llms()
    result = run(*command, "gemini")
    assert result.exit_code == 1
    assert "the main cases are locked until the freeze" in result.output


def test_after_the_freeze_the_main_cases_can_run(frozen_file, llms):
    llms(local=RUN)
    assert run("freeze").exit_code == 0
    saved = json.loads(frozen_file.read_text(encoding="utf-8"))
    assert saved["cases"]["main"] == 1
    assert saved["ollama"] == {"ollama": "0.1"}
    assert len(set(saved["local"]["setups"].values())) == len(saved["local"]["setups"])
    result = run(*MAIN_RUN, "local")
    assert result.exit_code == 0, result.output
    assert "case_001" in result.output
    assert (frozen_file.parent.parent / "runs/main/small_9b.jsonl").exists()


def test_a_second_freeze_is_refused(frozen_file, llms):
    llms()
    assert run("freeze").exit_code == 0
    before = frozen_file.read_text(encoding="utf-8")
    again = run("freeze")
    assert again.exit_code == 1
    assert "nothing may change" in again.output
    assert frozen_file.read_text(encoding="utf-8") == before


def test_a_changed_file_stops_the_main_runs(frozen_file, llms):
    llms()
    run("freeze")
    (frozen_file.parent.parent / "notes.txt").write_text("second", encoding="utf-8")
    result = run(*MAIN_RUN, "gemini")
    assert result.exit_code == 1
    assert "this is not the frozen setup any more" in result.output
    assert "notes.txt: " in result.output


def test_a_new_ollama_stops_only_the_local_llm(frozen_file, llms):
    local, _ = llms(gemini=RUN)
    run("freeze")
    local.version = "0.2"
    stopped = run(*MAIN_RUN, "local")
    assert stopped.exit_code == 1
    assert "ollama > ollama: 0.1 -> 0.2" in stopped.output
    result = run(*MAIN_RUN, "gemini")
    assert result.exit_code == 0, result.output

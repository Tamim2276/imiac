"""The progress bar of `tools/run_qwen_checks.sh`. A small fake program writes the same lines."""

import importlib.util
import sys
from pathlib import Path

import pytest

FILE = Path(__file__).parents[2] / "tools/run_qwen_checks.py"
FAKE = """
import sys
if sys.argv[1] == "write-checks":
    print("Session 1 was finished before")
    for session in range(2, 6):
        print(f"Session {session} starts\\n  stays  one_row a: 0.0% break it")
        print("  thrown one_row b: 90.0% break it")
        print(f"Session {session} is finished: 1 of 2 rules stay")
    print("All sessions: 4 different rules stay")
elif sys.argv[1] == "run-own":
    name, many = sys.argv[-1], MANY[sys.argv[-1]]
    print(f"small: 4 rules, 2 of {many} done")
    for number in range(3, many + 1):
        print(f"  {name}_{number:03}  6 s  Answer: both")
    if name == PROBLEM:
        sys.exit("Stopped: no connection")
"""


@pytest.fixture
def bar(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_qwen_checks", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "LOGS", tmp_path)
    module.unloads = []  # never talk to the real Ollama here
    monkeypatch.setattr(module, "unload", lambda: module.unloads.append(1))

    def use(problem=""):
        program = tmp_path / "fake.py"
        many = module.CASES | module.REAL_CASES
        start = f"PROBLEM = {problem!r}\nMANY = {many}\n"
        program.write_text(f"{start}{FAKE}", encoding="utf-8")
        monkeypatch.setattr(module, "PROGRAM", [sys.executable, str(program)])
        return module

    return use


def test_it_goes_to_the_end(bar, capsys):
    assert bar().run_all() == 0
    shown = capsys.readouterr().out
    assert "100% | runs: 60 of 60" in shown
    assert "All sessions: 4 different rules stay" in shown


def test_the_real_cases_have_no_writing_and_show_no_answers(bar, capsys):
    module = bar()
    assert module.run_all(real=True) == 0
    shown = capsys.readouterr().out
    assert "100% | runs: 116 of 116" in shown
    assert "session" not in shown
    assert "Answer" not in shown
    assert module.unloads


def test_the_model_is_unloaded_after_a_new_session_and_after_three_runs(bar):
    progress = bar().Progress()
    progress.read("Session 1 was finished before")
    assert progress.new == 0
    progress.read("Session 2 is finished: 1 of 2 rules stay")
    assert progress.new == 1
    for number in range(6):
        progress.read(f"  toy_{number:03}  6 s  Answer: both")
    assert progress.new == 3


def test_a_problem_stops_it_and_shows_the_reason(bar, capsys):
    assert bar("practice").run_all() == 1
    shown = capsys.readouterr().out
    assert "Stopped: no connection" in shown
    assert "Finished." not in shown


def test_the_line_shows_what_happens_now(bar):
    module = bar()
    progress = module.Progress()
    for line in ("Session 1 is finished: 15 of 20 rules stay", "Session 2 starts"):
        progress.read(line)
    for _ in range(10):
        progress.read("  stays  one_row      a: 0.0% break it")
    progress.read("  thrown one_row      b: 90.0% break it")
    line = module.draw(progress, 600, share_before=0.0, columns=200)
    assert "18% | session 2 of 5: 11 rules, 10 stay | 0:10:00 gone, ~0:4" in line
    assert "~? left" in module.draw(progress, 5, share_before=progress.share, columns=200)
    assert len(module.draw(progress, 600, share_before=0.0, columns=60)) == 59

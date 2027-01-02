"""The local LLM writes its checks in 5 sessions, and tries them on practice and toy cases.

Start it with `bash tools/run_qwen_checks.sh`. It runs the normal commands one after the other, and
reads their output to draw a live progress bar. With `real` at the end, it runs the real cases
instead (only after `whyfail freeze-own`).

Ollama keeps old conversations in the memory of the computer, up to 8 GB. On 2 January 2027 this
filled the memory and stopped the script. So the model is unloaded from time to time.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROGRAM = [str(Path(sys.executable).with_name("whyfail"))]
LOGS = Path("results/runs/qwen_checks")
SESSIONS = 5
MOST_RULES = 40  # in one session. Most sessions end earlier
CASES = {"practice": 20, "toy": 40}  # two agents for each case
REAL_CASES = {"new_faults": 80, "main": 20, "new_leagues": 16}
RUNS_PER_LOAD = 3  # after so many runs, the model is unloaded. Each run fills about 200 MB
OLLAMA, MODEL = "http://127.0.0.1:11434", "qwen3.5:9b"
WRITING = 0.7  # this share of the whole time, from earlier runs. The cases need the rest
SETTINGS = {
    "PYTHONPATH": "src",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "MLFLOW_DISABLE_TELEMETRY": "true",
}


class Progress:
    """Reads the output of the commands, line by line."""

    def __init__(self, sessions: int = SESSIONS, planned: int = sum(CASES.values())) -> None:
        self.to_write, self.planned = sessions, planned
        self.sessions = self.rules = self.stay = self.cases = self.new = 0

    def read(self, line: str) -> None:
        if re.match(r"Session \d+ (is|was) finished", line):
            self.sessions += 1
            self.new += found_new(line)
            self.rules = self.stay = 0
        elif re.match(r"  (stays|thrown) ", line):
            self.rules += 1
            self.stay += line.startswith("  stays")
        elif re.match(r"  [a-z_]+_\d+ ", line):
            self.cases += 1
            self.new += self.cases % RUNS_PER_LOAD == 0
        elif found := re.search(r"rules, (\d+) of \d+ done", line):
            self.cases += int(found[1])

    @property
    def share(self) -> float:
        now = min(self.rules / MOST_RULES, 0.9)
        cases = self.cases / self.planned
        if not self.to_write:
            return cases
        return WRITING * (self.sessions + now) / SESSIONS + (1 - WRITING) * cases

    def __str__(self) -> str:
        if self.sessions < self.to_write:
            now = f"{self.rules} rules, {self.stay} stay"
            return f"session {self.sessions + 1} of {self.to_write}: {now}"
        return f"runs: {self.cases} of {self.planned}"


def found_new(line: str) -> bool:
    """A session that was written now, not before this start."""
    return " is finished" in line


def unload() -> None:
    """Free the memory. Ollama first finishes the answer that it is writing, then loads again."""
    request = urllib.request.Request(
        f"{OLLAMA}/api/generate",
        data=json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with contextlib.suppress(OSError):  # it is only a help. The run itself notices a dead Ollama
        urllib.request.urlopen(request, timeout=10).close()


def draw(progress: Progress, seconds: float, share_before: float, columns: int) -> str:
    """One line. `share_before` was finished before this start, so it says nothing about speed."""
    moved = progress.share - share_before
    left = _clock(seconds * (1 - progress.share) / moved) if moved >= 0.02 else "?"
    width = 30 if columns >= 110 else 12
    full = int(progress.share * width)
    bar = "#" * full + "-" * (width - full)
    line = f"[{bar}] {progress.share:4.0%} | {progress} | {_clock(seconds)} gone, ~{left} left"
    return line[: columns - 1]


def run_all(real: bool = False) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    cases = REAL_CASES if real else CASES
    steps = {} if real else {"write": ["write-checks", "--llm", "local"]}
    steps |= {name: ["run-own", "--llm", "local", "--cases", name] for name in cases}
    progress = Progress(0 if real else SESSIONS, sum(cases.values()))
    started, before, unloads = time.monotonic(), None, 0
    what = "runs the real cases" if real else "writes its checks, then tries them on test cases"
    print(f"Qwen {what}. Ctrl+C stops it.")
    unload()
    for name, command in steps.items():
        log = LOGS / f"{name}.txt"
        process = subprocess.Popen(
            [*PROGRAM, *command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            env=os.environ | SETTINGS,
        )
        reader = threading.Thread(target=_follow, args=(process, progress, log), daemon=True)
        reader.start()
        try:
            while reader.is_alive():
                reader.join(1)
                if progress.new > unloads:
                    unloads = progress.new
                    unload()
                # Everything up to the first new rule or case was there before this start.
                if before is None and (progress.rules or progress.cases):
                    before = progress.share
                share_before = progress.share if before is None else before
                columns = shutil.get_terminal_size((100, 20)).columns
                line = draw(progress, time.monotonic() - started, share_before, columns)
                print(f"\r\033[K{line}", end="", flush=True)
            code = process.wait()
        except KeyboardInterrupt:
            process.kill()
            print(
                "\n\nStopped. Nothing that was finished is lost. Start the script again to go on."
            )
            return 130
        if code:
            print(f"\n\nIt stopped with a problem:\n{_end_of(log)}")
            print(f"Start the script again to go on. The whole log: {log}")
            return code
    if real:  # nobody reads these answers before Day 4
        print("\n\nFinished.")
        return 0
    print(f"\n\nFinished.\n{_end_of(LOGS / 'write.txt', lines=1)}")
    for name in CASES:
        print(f"\n{name} cases:", flush=True)
        subprocess.run([*PROGRAM, "score-own", "--cases", name], env=os.environ | SETTINGS)
    return 0


def _follow(process: subprocess.Popen[str], progress: Progress, log: Path) -> None:
    with log.open("w", encoding="utf-8", newline="\n") as file:
        for line in process.stdout or ():
            file.write(line)
            file.flush()
            progress.read(line)


def _end_of(log: Path, lines: int = 5) -> str:
    return "\n".join(log.read_text(encoding="utf-8").splitlines()[-lines:])


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02}:{rest:02}"


if __name__ == "__main__":
    sys.exit(run_all(real=sys.argv[1:] == ["real"]))

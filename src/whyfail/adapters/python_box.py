"""Run Python code that an LLM has written, in a closed box.

The box is a program of its own (`tools/python_box`). It gets some tables and pieces of code, and
nothing else: no files of this project, no internet, no environment variables. So the code can never
read the truth of a case or the key for Gemini.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

_START_SECONDS = 60.0  # Python and pandas need about 4 seconds to load
_LIMITS = [
    *("--no-prompt", "--no-remote", "--no-npm", "--no-config"),
    "--v8-flags=--max-old-space-size=2048",
]
_INSTALL = "cd tools/python_box && npm ci --ignore-scripts && npm run packages"


class BoxError(Exception):
    """The box itself does not work, for example because it is not installed."""


class CodeStoppedError(Exception):
    """The code needed too much time or memory. The box is new now, with fresh tables."""


@dataclass(frozen=True)
class BoxReply:
    """What one piece of code did. `output` is its last value, or the final answer."""

    logs: str = ""
    output: Any = None
    final: bool = False
    error: str | None = None


class PythonBox:
    """One box for one case. The variables stay between two pieces of code."""

    def __init__(self, folder: Path, seconds: float) -> None:
        self._folder = folder.resolve()
        self._seconds = seconds
        self._tables = ""
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._problems = tempfile.TemporaryFile("w+", encoding="utf-8")  # noqa: SIM115

    def open(self, tables: Mapping[str, pd.DataFrame]) -> None:
        """Start an empty box, and put these tables into it."""
        self._tables = json.dumps({"tables": {name: _pack(one) for name, one in tables.items()}})
        self._start()

    def run(self, code: str) -> BoxReply:
        if self._process is None:
            raise BoxError("open the box first")
        self._send(json.dumps({"code": code}))
        reply = self._receive(self._seconds)
        if reply is not None:
            return BoxReply(**json.loads(reply))
        ended = self._process.poll() is not None
        self._start()
        reason = "used too much memory" if ended else f"ran for more than {self._seconds:.0f} s"
        raise CodeStoppedError(
            f"The code {reason} and was stopped. Your variables are lost. The tables are loaded"
            " again. Use faster code"
        )

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            for pipe in (self._process.stdin, self._process.stdout):
                with contextlib.suppress(OSError):  # an unsent rest does not matter any more
                    pipe.close()
            self._process = None

    def _start(self) -> None:
        self.close()
        self._lines = queue.Queue()
        self._process = subprocess.Popen(
            [_find_deno(self._folder), "run", *_LIMITS, f"--allow-read={self._folder}", "box.mjs"],
            cwd=self._folder,
            env=_small_environment(self._folder),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._problems,
            text=True,
            encoding="utf-8",
        )
        reading = (self._process.stdout, self._lines)
        threading.Thread(target=_read_lines, args=reading, daemon=True).start()
        self._send(self._tables)
        if self._receive(_START_SECONDS) is None:
            self.close()
            self._problems.seek(0)
            raise BoxError(f"the box did not start: {self._problems.read()[-500:].strip()}")

    def _send(self, line: str) -> None:
        with contextlib.suppress(OSError):  # the box is dead, and `_receive` notices it
            self._process.stdin.write(f"{line}\n")
            self._process.stdin.flush()

    def _receive(self, seconds: float) -> str | None:
        """The next line, or None if there is none in time or the box has ended."""
        try:
            return self._lines.get(timeout=seconds) or None
        except queue.Empty:
            return None


def _read_lines(pipe: Any, lines: queue.Queue[str]) -> None:  # noqa: ANN401
    with contextlib.suppress(ValueError, OSError):  # the box was closed while we were reading
        for line in pipe:
            lines.put(line)
    lines.put("")


def _pack(table: pd.DataFrame) -> dict[str, Any]:
    """A table as plain values, with the type of every column."""
    rows = json.loads(table.to_json(orient="values", double_precision=15))
    return {"types": {name: str(kind) for name, kind in table.dtypes.items()}, "rows": rows}


def _find_deno(folder: Path) -> str:
    """The program is in a folder with the name of the system, for example win32-x64."""
    found = sorted(folder.glob("node_modules/@deno/*/deno*"))
    if not found:
        raise BoxError(f"the closed box is not installed. Use: {_INSTALL}")
    return str(found[0])


def _small_environment(folder: Path) -> dict[str, str]:
    """Only what Deno needs to start. The key for Gemini must not be here."""
    needed = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
    cache = str(folder / "node_modules" / ".deno_cache")
    return {**needed, "DENO_DIR": cache, "DENO_NO_UPDATE_CHECK": "1", "NO_COLOR": "1"}

"""The Python side of the box. `box.mjs` starts it with Pyodide.

The variables stay between two pieces of code, like in a notebook.
"""

import contextlib
import io
import json
import traceback
from typing import Any, Never

import pandas as pd
from pyodide.code import eval_code

FILE = "<your code>"
# Without this, pandas hides the columns in the middle of a wide table.
pd.set_option("display.max_columns", None, "display.width", 200)
_space = {}


class _FinalAnswer(BaseException):
    """Ends the code at once, also inside `try: ... except Exception`."""


def _final_answer(answer: object) -> Never:
    raise _FinalAnswer(answer)


def answer(line: str) -> str:
    """One request as JSON: new tables, or a piece of code."""
    request = json.loads(line)
    reply = _load(request["tables"]) if "tables" in request else _run(request["code"])
    return json.dumps(reply)


def _load(tables: dict[str, Any]) -> dict[str, Any]:
    _space.clear()
    _space["__name__"] = "__main__"
    for name, table in tables.items():
        frame = pd.DataFrame(table["rows"], columns=list(table["types"]))
        _space[name] = frame.astype(table["types"])
    return {"loaded": list(tables)}


def _run(code: str) -> dict[str, Any]:
    reply = {"logs": "", "output": None, "final": False, "error": None}
    printed = io.StringIO()
    _space["final_answer"] = _final_answer
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        try:
            value = eval_code(code, _space, filename=FILE)
            reply["output"] = None if value is None else str(value)
        except _FinalAnswer as final:
            reply |= {"final": True, "output": _plain(final.args[0])}
        except BaseException as error:
            reply["error"] = _describe(error)
    return {**reply, "logs": printed.getvalue()}


def _plain(value: object) -> object:
    """The answer without types that JSON does not know."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def _describe(error: BaseException) -> str:
    """The error, and the lines of the LLM's own code that led to it."""
    own = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == FILE]
    lines = [f"line {frame.lineno}, in {frame.name}" for frame in own]
    message = "".join(traceback.format_exception_only(error)).strip()
    return "\n".join([*lines, message])

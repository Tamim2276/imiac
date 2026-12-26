"""Describe the parameters of a function that an LLM may call."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

WHOLE_NUMBERS = {"type": "array", "items": {"type": "integer"}}


def parameters(**kinds: str | Sequence[str] | dict[str, Any]) -> dict[str, Any]:
    """A text is a JSON type, a list is a choice between fixed values, a dict is a JSON schema.

    Use a list where possible. With free text, an LLM may write "period A" instead of "A".
    """
    return {
        "type": "object",
        "properties": {name: _schema(kind) for name, kind in kinds.items()},
        "required": list(kinds),
    }


def _schema(kind: str | Sequence[str] | dict[str, Any]) -> dict[str, Any]:
    if isinstance(kind, dict):
        return kind
    if isinstance(kind, str):
        return {"type": kind}
    return {"type": "string", "enum": [str(value) for value in kind]}

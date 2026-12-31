"""The frozen setup: a list of everything that must stay the same during the main runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MISSING = "nothing"
# Ollama lists the settings of a model in a new order after each start: "top_k 20 top_p 0.95"
IN_ANY_ORDER = "ollama > parameters"


def find_changes(frozen: Mapping[str, Any], present: Mapping[str, Any]) -> list[str]:
    """What is not the same any more, one line for each value.

    Only the parts in `present` are compared. So a run of one LLM does not need the other one.
    """
    before = _flat({part: frozen.get(part, {}) for part in present})
    now = _flat(present)
    return [
        f"{name}: {before.get(name, MISSING)} -> {now.get(name, MISSING)}"
        for name in sorted(before.keys() | now.keys())
        if not _same(name, before.get(name, MISSING), now.get(name, MISSING))
    ]


def _same(name: str, before: str, now: str) -> bool:
    if name == IN_ANY_ORDER:
        return _pairs(before) == _pairs(now)
    return before == now


def _pairs(text: str) -> list[tuple[str, ...]]:
    """ "top_k 20 top_p 0.95" becomes [("top_k", "20"), ("top_p", "0.95")], sorted."""
    words = text.split()
    return sorted(tuple(words[start : start + 2]) for start in range(0, len(words), 2))


def _flat(values: Mapping[str, Any], above: str = "") -> dict[str, str]:
    """{"a": {"b": 1}} becomes {"a > b": "1"}."""
    flat: dict[str, str] = {}
    for key, value in values.items():
        name = f"{above}{key}"
        if isinstance(value, Mapping):
            flat |= _flat(value, f"{name} > ")
        else:
            flat[name] = str(value)
    return flat

"""The frozen setup: a list of everything that must stay the same during the main runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MISSING = "nothing"


def find_changes(frozen: Mapping[str, Any], present: Mapping[str, Any]) -> list[str]:
    """What is not the same any more, one line for each value.

    Only the parts in `present` are compared. So a run of one LLM does not need the other one.
    """
    before = _flat({part: frozen.get(part, {}) for part in present})
    now = _flat(present)
    return [
        f"{name}: {before.get(name, MISSING)} -> {now.get(name, MISSING)}"
        for name in sorted(before.keys() | now.keys())
        if before.get(name, MISSING) != now.get(name, MISSING)
    ]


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

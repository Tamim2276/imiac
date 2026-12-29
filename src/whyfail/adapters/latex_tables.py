"""Save a table as a LaTeX file, so that no number is copied into the paper by hand.

In the paper: \\input{../results/tables/paper/right_causes.tex} inside a table.
It needs the package booktabs.
"""

from __future__ import annotations

import re
from itertools import groupby
from pathlib import Path

import pandas as pd

_SPECIAL = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}


def save_latex(path: Path, table: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_latex(table), encoding="utf-8", newline="\n")
    return path


def to_latex(table: pd.DataFrame) -> str:
    """Text is on the left, numbers on the right. A name that repeats in column 1 is shown once."""
    numbers = [pd.api.types.is_numeric_dtype(table[name]) for name in table]
    shape = "".join("r" if number else "l" for number in numbers)
    lines = [r"\begin{tabular}{@{}" + shape + r"@{}}", r"\toprule", *_header(list(table))]
    lines.append(r"\midrule")
    before = None
    repeats = table.iloc[:, 0].duplicated().any()
    for row in table.itertuples(index=False):
        cells = [_cell(value) for value in row]
        if repeats and row[0] == before:
            cells[0] = ""
        elif repeats and before is not None:
            lines.append(r"\addlinespace")
        before = row[0]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _header(names: list[str]) -> list[str]:
    """`Gemini|hidden` and `Gemini|famous` get one common title over two columns."""
    if not any("|" in name for name in names):
        return [" & ".join(map(_cell, names)) + r" \\"]
    parts = [name.split("|") if "|" in name else ["", name] for name in names]
    top, rules, place = [], [], 1
    for title, group in groupby(parts, key=lambda part: part[0]):
        size = len(list(group))
        if title:
            top.append(rf"\multicolumn{{{size}}}{{c}}{{{_cell(title)}}}")
            rules.append(rf"\cmidrule(lr){{{place}-{place + size - 1}}}")
        else:
            top += [""] * size
        place += size
    below = " & ".join(_cell(part[1]) for part in parts)
    return [" & ".join(top) + r" \\", "".join(rules), below + r" \\"]


def _cell(value: object) -> str:
    text = "".join(_SPECIAL.get(letter, letter) for letter in str(value))
    return re.sub(r"-(?=\d)", "$-$", text)  # a real minus sign, not a hyphen

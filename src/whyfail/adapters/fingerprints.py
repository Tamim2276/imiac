"""Fingerprints of files, and versions of packages.

A fingerprint (SHA-256) is a short code of a file. If one letter changes, the code changes too.
"""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path


def fingerprint(path: Path) -> str:
    """Of one file. Git may change the line endings, so they do not count."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint_of_folder(folder: Path) -> str:
    """Of all files in a folder together, with their names."""
    parts = [
        f"{path.relative_to(folder).as_posix()} {hashlib.sha256(path.read_bytes()).hexdigest()}"
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def package_versions(names: Iterable[str]) -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(name) for name in names}}

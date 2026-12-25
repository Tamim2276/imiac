"""Read the match files of cricsheet.org. One zip file holds all matches of a league."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from datetime import date
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from whyfail.application.ports import BallRecord, MatchRecord

NOT_LEGAL = {"wides", "noballs"}
NOT_A_WICKET = {"retired hurt", "retired not out"}


class SourceError(Exception):
    """The file is missing, or it is not the file that we used for the study."""


class CricsheetSource:
    def __init__(self, league: str, file: Path, sha256: str) -> None:
        self._league = league
        self._file = file
        self._sha256 = sha256

    def read(self) -> Iterable[MatchRecord]:
        self._check_file()
        with ZipFile(self._file) as archive:
            for name in archive.namelist():
                if name.endswith(".json"):
                    yield read_match(self._league, Path(name).stem, json.loads(archive.read(name)))

    def _check_file(self) -> None:
        if not self._file.exists():
            raise SourceError(f"{self._file} is missing. See Day 2 in plan.md for the download.")
        if hashlib.sha256(self._file.read_bytes()).hexdigest() != self._sha256:
            raise SourceError(
                f"{self._file} is not the file that we used. Cricsheet may have a newer one. "
                "To use it, change sha256 in configs/data.yaml and build everything again."
            )


def read_match(league: str, match: str, content: dict[str, Any]) -> MatchRecord:
    """Read one match. The first innings in a file is always the normal first innings."""
    info = content["info"]
    first, *others = content["innings"]
    target = others[0].get("target", {}) if others else {}
    return MatchRecord(
        match=match,
        league=league,
        season_name=str(info["season"]),
        date=date.fromisoformat(info["dates"][0]),
        venue=info["venue"],
        batting_team=first["team"],
        bowling_team=next(team for team in info["teams"] if team != first["team"]),
        has_result=info["outcome"].get("result") != "no result",
        rain_rule="method" in info["outcome"],
        target=target.get("runs"),
        target_overs=target.get("overs"),
        balls=tuple(_read_balls(first["overs"])),
    )


def _read_balls(overs: Iterable[dict[str, Any]]) -> Iterator[BallRecord]:
    """Cricsheet counts overs from 0. We count from 1, as people do."""
    for over in overs:
        for number, ball in enumerate(over["deliveries"], start=1):
            yield BallRecord(
                over=over["over"] + 1,
                ball=number,
                batter=ball["batter"],
                bowler=ball["bowler"],
                runs=ball["runs"]["total"],
                extras=ball["runs"]["extras"],
                legal=not NOT_LEGAL & set(ball.get("extras", {})),
                wicket=any(w["kind"] not in NOT_A_WICKET for w in ball.get("wickets", [])),
            )

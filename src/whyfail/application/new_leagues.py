"""The second test, on two leagues that the main cases never use.

The rules for the cases are the same as before. This file has only what is different: which matches
count, and that a bug may copy the real changes of all four leagues.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from whyfail.application.build_cases import BuiltCase, CaseBuilder, build_cases, plan_main_cases
from whyfail.application.half_seasons import HalfSeason
from whyfail.application.ports import MatchRecord
from whyfail.application.prepare_data import DataError


@dataclass(frozen=True)
class MatchChoice:
    """Which matches do we leave out, and in which leagues is the season just the year?"""

    left_out_seasons: Mapping[str, Sequence[str]]
    left_out_matches: Sequence[str]
    season_is_year: Sequence[str]


def choose_matches(matches: Iterable[MatchRecord], choice: MatchChoice) -> list[MatchRecord]:
    """Stop if something to leave out is not there: then the name in the config is wrong."""
    seasons = {
        (league, name) for league, names in choice.left_out_seasons.items() for name in names
    }
    single = set(choice.left_out_matches)
    kept, found = [], set()
    for match in matches:
        reasons = {(match.league, match.season_name)} & seasons | {match.match} & single
        if reasons:
            found |= reasons
        elif match.league in choice.season_is_year:
            kept.append(replace(match, season_name=str(match.date.year)))
        else:
            kept.append(match)
    if missing := (seasons | single) - found:
        raise DataError(f"nothing to leave out: {', '.join(sorted(map(str, missing)))}")
    return kept


def build_new_cases(
    builder: CaseBuilder, leagues: Iterable[str], prefix: str, seed: int
) -> tuple[list[BuiltCase], pd.DataFrame]:
    """Every real change and every bug in these leagues. No case is chosen by hand.

    `builder` also knows the half-seasons of the old leagues. A bug may copy their real changes, but
    no case uses their matches.
    """
    own: dict[str, HalfSeason] = {
        name: half for name, half in builder.halves.items() if half.league in set(leagues)
    }
    return build_cases(plan_main_cases(own, []), builder, prefix, seed, only_sure=True)

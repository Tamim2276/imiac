"""Hide where a case comes from: every name becomes a random code, and there are no dates.

Real names would tell an agent the season, and then it could answer from memory.
"""

import numpy as np
import pandas as pd

# Only these columns go into a case.
INNINGS_COLUMNS = [
    *["match", "period", "venue", "batting_team", "bowling_team"],
    *["runs_10", "wickets_10", "total", "predicted"],
]
BALL_COLUMNS = [
    *["match", "over", "ball", "batter", "bowler"],
    *["runs", "extras", "legal", "wicket"],
]


def hide_names(
    innings: pd.DataFrame, balls: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The matches get numbers in the order of the innings table. All other codes are random."""
    rng = np.random.default_rng(seed)
    teams = _random_codes("Team", innings[["batting_team", "bowling_team"]], rng)
    venues = _random_codes("Venue", innings[["venue"]], rng)
    players = _random_codes("Player", balls[["batter", "bowler"]], rng)
    matches = _codes("Match", list(innings["match"]))

    hidden_innings = innings.assign(
        match=innings["match"].map(matches),
        venue=innings["venue"].map(venues),
        batting_team=innings["batting_team"].map(teams),
        bowling_team=innings["bowling_team"].map(teams),
    )
    hidden_balls = balls.assign(
        match=balls["match"].map(matches),
        batter=balls["batter"].map(players),
        bowler=balls["bowler"].map(players),
    ).sort_values(["match", "over", "ball"])
    return (
        hidden_innings[INNINGS_COLUMNS].reset_index(drop=True),
        hidden_balls[BALL_COLUMNS].reset_index(drop=True),
    )


def _random_codes(kind: str, names: pd.DataFrame, rng: np.random.Generator) -> dict[str, str]:
    different = np.unique(names.to_numpy(dtype=str))
    return _codes(kind, list(rng.permutation(different)))


def _codes(kind: str, names: list[str]) -> dict[str, str]:
    """All codes have the same length: Player_007 and Player_112."""
    digits = max(2, len(str(len(names))))
    return {name: f"{kind}_{number:0{digits}}" for number, name in enumerate(names, start=1)}

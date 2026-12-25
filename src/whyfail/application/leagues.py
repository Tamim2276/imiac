"""A league with its old score model: what we need to look at any of its seasons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from whyfail.application.ports import Predictor, ScoreModel
from whyfail.application.score_errors import learn
from whyfail.domain.innings import BALL_KEY, STATE_OVERS, Matches


@dataclass(frozen=True, eq=False)
class League:
    """All matches of a league. `predict` is the old model, which learned from early seasons."""

    matches: Matches
    predict: Predictor

    def season(self, season: int) -> Matches:
        innings = self.matches.innings[self.matches.innings["season"] == season]
        balls = self.matches.balls
        return Matches(innings, balls[balls["match"].isin(innings["match"])])

    @property
    def names(self) -> set[str]:
        """All teams and grounds."""
        return set(self.matches.innings[["batting_team", "bowling_team", "venue"]].stack())


def make_leagues(
    innings: pd.DataFrame,
    balls: pd.DataFrame,
    model: ScoreModel,
    old_models: Mapping[str, Sequence[int]],
) -> dict[str, League]:
    """`old_models` has the first and the last season that the old model of a league learns from."""
    early = balls[balls["over"] <= STATE_OVERS].sort_values(BALL_KEY, ignore_index=True)
    leagues = {}
    for name, (first, last) in old_models.items():
        own = innings[innings["league"] == name]
        predict = learn(own[own["season"].between(first, last)], model)
        leagues[name] = League(Matches(own, early[early["match"].isin(own["match"])]), predict)
    return leagues

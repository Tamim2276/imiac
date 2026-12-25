"""Fake LLMs, models, runs and matches for the tests: fast, free, and always the same."""

from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np
import pandas as pd

from whyfail.application.ports import (
    BallRecord,
    FunctionCall,
    FunctionResult,
    FunctionSpec,
    MatchRecord,
    Reply,
    RunStats,
)
from whyfail.domain.innings import Matches, state_after_10


class FakeChat:
    """Plays back prepared replies, one list for each session, and remembers what it got."""

    name = "fake"

    def __init__(self, sessions: Sequence[Sequence[Reply | Exception]]) -> None:
        self._sessions = [list(replies) for replies in sessions]
        self._replies: list[Reply | Exception] = []
        self.received: list[tuple[str, object]] = []

    def start(self, system: str, functions: Sequence[FunctionSpec]) -> None:
        self._replies = self._sessions.pop(0)
        self.received.append(("start", [function.name for function in functions]))

    def send(self, message: str) -> Reply:
        self.received.append(("send", message))
        return self._next()

    def send_results(self, results: Sequence[FunctionResult]) -> Reply:
        self.received.append(("results", list(results)))
        return self._next()

    def close(self) -> RunStats:
        self.received.append(("close", None))
        return RunStats(replies=1, input_tokens=100, output_tokens=10, seconds=0.5)

    def _next(self) -> Reply:
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeTracker:
    """Remembers the runs instead of saving them."""

    def __init__(self) -> None:
        self.runs: list[dict[str, object]] = []

    def log_run(self, experiment, name, settings, numbers, files=(), by_season=None):
        run = {"experiment": experiment, "name": name, "settings": dict(settings)}
        results = {"numbers": dict(numbers), "files": list(files), "by_season": by_season}
        self.runs.append({**run, **results})


def call(name: str, call_id: str = "c1", **arguments: object) -> Reply:
    """A reply with one function call."""
    return Reply(calls=(FunctionCall(call_id, name, dict(arguments)),))


def make_balls(overs: int = 20, runs: int = 1, wickets_at: Sequence[tuple[int, int]] = ()):
    """A first innings with 6 legal balls in every over, and the same runs for every ball."""
    return tuple(
        BallRecord(over, ball, f"bat{over % 2}", "bowl", runs, 0, True, (over, ball) in wickets_at)
        for over in range(1, overs + 1)
        for ball in range(1, 7)
    )


def make_match(match: str = "m1", **changes: object) -> MatchRecord:
    """A normal match: 20 overs, 120 runs, target 121. Change what the test needs."""
    normal = {
        "match": match,
        "league": "IPL",
        "season_name": "2020/21",
        "date": date(2020, 10, 1),
        "venue": "Old Ground",
        "batting_team": "Reds",
        "bowling_team": "Blues",
        "has_result": True,
        "rain_rule": False,
        "target": 121,
        "target_overs": 20,
        "balls": make_balls(),
    }
    return MatchRecord(**{**normal, **changes})


class AverageRunsModel:
    """Predicts the runs after 10 overs plus what usually came after that in training."""

    name = "average runs"

    def __init__(self) -> None:
        self.trained_on: list[list[int]] = []

    def train(self, inputs: pd.DataFrame, totals: pd.Series):
        self.trained_on.append(sorted(totals.index.unique()))
        still_to_come = (totals - inputs["runs_10"]).mean()
        return lambda matches: (matches["runs_10"] + still_to_come).to_numpy()


def make_seasons(still_to_come: dict[int, int], matches: int = 20) -> pd.DataFrame:
    """Matches with their inputs. In every season, the same runs come after 10 overs.

    The index is the season, so that a test can see which seasons a model learned from.
    """
    rng = np.random.default_rng(5)
    rows = [
        {
            "league": "IPL",
            "season": season,
            "runs_10": (runs := int(rng.integers(50, 100))),
            "wickets_10": 2,
            "runs_6_to_10": 40,
            "venue_average": 160.0,
            "batting_average": 160.0,
            "bowling_average": 160.0,
            "total": runs + later + luck,
        }
        for season, later in still_to_come.items()
        for luck in rng.permutation(np.linspace(-15, 15, matches))
    ]
    return pd.DataFrame(rows).set_index("season", drop=False).rename_axis(None)


def make_balls_table(matches: Sequence[str], overs: int = 10) -> pd.DataFrame:
    """Random balls. Every over has 6 legal balls, and its third ball is always a wide."""
    names = ["match", "over", "ball"]
    order = pd.MultiIndex.from_product([matches, range(1, overs + 1), range(1, 8)], names=names)
    balls = order.to_frame(index=False)
    rng = np.random.default_rng(5)
    legal = balls["ball"] != 3
    wicket = legal & (rng.random(len(balls)) < 0.06)
    already_out = wicket.groupby(balls["match"]).cumsum() - wicket
    return balls.assign(
        batter=[f"bat{number}" for number in already_out + balls["over"] % 2],
        bowler=[f"bowl{over % 5}" for over in balls["over"]],
        runs=np.where(legal, rng.choice([0, 0, 1, 1, 2, 4, 6], len(balls)), 1),
        extras=np.where(legal, 0, 1),
        legal=legal,
        wicket=wicket,
    )


def make_matches(still_to_come: Mapping[int, int], matches: int = 20) -> Matches:
    """Matches with their balls. In every season, exactly the same runs come after 10 overs."""
    seasons = {f"{season}-{n:02}": season for season in still_to_come for n in range(matches)}
    balls = make_balls_table(list(seasons))
    innings = state_after_10(balls).reset_index()
    season = innings["match"].map(seasons)
    day = pd.to_timedelta(innings.index % matches, unit="D")
    return Matches(
        innings.assign(
            league="IPL",
            season=season,
            date=pd.to_datetime(season.astype(str) + "-04-01") + day,
            venue="Hill",
            batting_team="Reds",
            bowling_team="Blues",
            venue_average=160.0,
            batting_average=160.0,
            bowling_average=160.0,
            total=innings["runs_10"] + season.map(still_to_come),
        ),
        balls,
    )

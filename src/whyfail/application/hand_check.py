"""Describe a few random matches, so that a person can compare them with real scorecards."""

import pandas as pd


def pick_matches(innings: pd.DataFrame, count: int, seed: int) -> list[str]:
    return innings["match"].sample(count, random_state=seed).tolist()


def describe_match(balls: pd.DataFrame, innings: pd.DataFrame, match: str) -> str:
    row = innings.set_index("match").loc[match]
    batter, runs = _best(balls[balls["match"] == match])
    return "\n".join(
        [
            f"{row['league']} {row['season']}, {row['date']:%d %B %Y}, {row['venue']}",
            f"   {row['batting_team']} batted first against {row['bowling_team']}",
            f"   total: {row['total']}/{row['wickets']}",
            f"   after 10 overs: {row['runs_10']}/{row['wickets_10']}",
            f"   best batter: {batter}, {runs} runs",
        ]
    )


def _best(balls: pd.DataFrame) -> tuple[str, int]:
    """The batter with the most runs. Extras do not count for the batter."""
    runs = (balls["runs"] - balls["extras"]).groupby(balls["batter"]).sum()
    return str(runs.idxmax()), int(runs.max())

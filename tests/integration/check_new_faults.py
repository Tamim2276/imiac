"""Stage 2, step 1.6: compare every case with new faults with the untouched data.

It does not use the code that built the cases. The names are hidden, but the order of the matches
and of the balls is the same, so every value can be compared. Run it again with:

    uv run python tests/integration/check_new_faults.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[2]
CASES = ROOT / "data/new_faults/cases"
VALUES = ["over", "ball", "runs", "extras", "legal", "wicket"]
MAY_CHANGE = {
    "swapped_runs": {"runs", "extras"},
    "noisy_runs": {"runs"},
    "scaled_runs": {"runs"},
    "missing_wickets": {"wicket"},
    "swapped_wickets": {"wicket", "legal"},
    "wrong_wickets": {"wicket"},
}


def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    folders = [ROOT / "data/processed", ROOT / "data/new_leagues/processed"]
    innings, balls = (
        pd.concat([pd.read_parquet(folder / f"{name}.parquet") for folder in folders])
        for name in ("innings", "balls")
    )
    return innings, balls[balls["over"] <= 10].sort_values(["match", "over", "ball"])


def half_season(innings: pd.DataFrame, name: str) -> pd.DataFrame:
    league, season, half = name.split()
    own = innings[(innings["league"] == league) & (innings["season"] == int(season))]
    own = own.sort_values(["date", "match"])
    middle = len(own) // 2
    return own.iloc[:middle] if half == "H1" else own.iloc[middle:]


def check(row: pd.Series, innings: pd.DataFrame, balls: pd.DataFrame) -> dict[str, object]:
    clean = half_season(innings, row["half"])
    shown = pd.read_parquet(CASES / row["case"] / "innings.parquet")
    shown = shown[shown["period"] == "B"]
    assert shown["total"].tolist() == clean["total"].tolist(), "a final total is wrong"

    got = pd.read_parquet(CASES / row["case"] / "balls.parquet")
    parts = []
    for hidden, real in zip(shown["match"], clean["match"], strict=True):
        new = got[got["match"] == hidden].sort_values(["over", "ball"])[VALUES]
        old = balls[balls["match"] == real][VALUES]
        assert len(new) == len(old), "a ball is missing or repeated"
        new.columns = [f"{name}_new" for name in VALUES]
        parts.append(pd.concat([one.reset_index(drop=True) for one in (old, new)], axis=1))
    both = pd.concat(parts, ignore_index=True)
    changed = {name for name in VALUES if not both[name].equals(both[f"{name}_new"])}
    assert changed, "nothing is broken"
    assert changed <= MAY_CHANGE[row["bug"]], f"{changed} changed"
    is_hit = pd.concat([both[one].ne(both[f"{one}_new"]) for one in changed], axis=1).any(axis=1)
    return {
        "case": row["case"],
        "fault": row["bug"],
        "half": row["half"],
        "size": row["size"],
        "changed": int(is_hit.sum()),
        "balls": len(both),
        "runs_10": both["runs"].sum() / len(clean),
        "runs_10_new": both["runs_new"].sum() / len(clean),
        "wickets_10": both["wicket"].sum() / len(clean),
        "wickets_10_new": both["wicket_new"].sum() / len(clean),
        "direction": row["b_direction"],
        "without_fault": row["b_clean_direction"],
        "example": both[is_hit].iloc[0].to_dict(),
    }


def main() -> None:
    truth = pd.read_csv(CASES / "truth.csv")
    innings, balls = load_clean()
    table = pd.DataFrame(check(row, innings, balls) for _, row in truth.iterrows())
    print(table.drop(columns="example").sort_values(["fault", "case"]).round(2).to_string())
    print("\nOne changed ball of every fault:")
    for fault, rows in table.groupby("fault"):
        ball = rows["example"].iloc[0]
        text = ", ".join(
            f"{name} {ball[name]} -> {ball[f'{name}_new']}"
            for name in VALUES
            if ball[name] != ball[f"{name}_new"]
        )
        place = f"over {ball['over']}, ball {ball['ball']}"
        print(f"  {fault:16} {rows['case'].iloc[0]}, {place}: {text}")
    print(f"\nAll {len(table)} cases are right: no total changed, and only the faulty columns did.")


if __name__ == "__main__":
    main()

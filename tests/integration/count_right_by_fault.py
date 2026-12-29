"""Right causes for every kind of fault, in the 85 main cases with a hidden season.

We counted this after the results, so it is not a planned test. It reads only saved files:

    uv run python tests/integration/count_right_by_fault.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[2]
LOGS = {"Gemini": "gemini-3.8-live.jsonl", "Qwen": "qwen3.5_9b.jsonl"}
AGENTS = {"one_prompt": "One prompt", "normal": "Free agent", "split": "Guided agent"}


def count_right(log: Path, truth: pd.DataFrame) -> Counter[tuple[str, str]]:
    """The first finished run of every case counts, like in all other tables."""
    seen, right = set(), Counter()
    for line in log.read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        key = run["agent"], run["case"]
        skip = run["label"] != "hidden" or run["agent"] not in AGENTS or run["error"]
        if skip or key in seen:
            continue
        seen.add(key)
        case = truth.loc[run["case"]]
        if run["answer"] and run["answer"]["cause"] == case["cause"]:
            right[run["agent"], case["bug"]] += 1
    return right


def main() -> None:
    truth = pd.read_csv(ROOT / "data/cases/truth.csv", index_col="case")
    truth = truth[truth.index.str.startswith("case_")].fillna({"bug": "none"})
    cases = truth["bug"].value_counts()
    rows = []
    for llm, name in LOGS.items():
        right = count_right(ROOT / "results/runs/main" / name, truth)
        for agent, shown in AGENTS.items():
            rows.append({"LLM": llm, "Agent": shown} | {b: right[agent, b] for b in cases.index})
    table = pd.DataFrame(rows).rename(columns={bug: f"{bug} /{n}" for bug, n in cases.items()})
    print(table.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()

"""Compare our first-innings scores with the match lists on Wikipedia.

This is a check to run by hand, not a test. It needs the internet and takes a minute:
    uv run python tests/integration/compare_with_wikipedia.py
"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

# Seasons whose Wikipedia page has a list of all matches or most of them.
PAGES = {
    ("IPL", 2008): "2008 Indian Premier League",
    ("IPL", 2019): "2019 Indian Premier League",
    ("IPL", 2022): "2022 Indian Premier League",
    ("IPL", 2023): "2023 Indian Premier League",
    ("IPL", 2024): "2024 Indian Premier League",
    ("IPL", 2025): "2025 Indian Premier League",
    ("IPL", 2026): "2026 Indian Premier League",
    ("BPL", 2017): "2017 Bangladesh Premier League",
    ("BPL", 2023): "2023 Bangladesh Premier League",
    ("BPL", 2025): "2025 Bangladesh Premier League",
}
INNINGS = Path(__file__).parents[2] / "data/processed/innings.parquet"
PAUSE_SECONDS = 4  # Wikipedia refuses fast requests
BOX = r"\{\{\s*(?:Single-innings cricket match|Limited overs match(?:es)?)"


def read_page(title):
    question = {"action": "parse", "page": title, "prop": "wikitext", "redirects": 1}
    query = urllib.parse.urlencode({**question, "format": "json", "formatversion": 2})
    request = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{query}", headers={"User-Agent": "score-check/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response).get("parse", {}).get("wikitext", "")


def read_day(box):
    """Return (month, day). Some lists leave the year out and one has a wrong year."""
    line = re.search(r"\|\s*date\s*=([^\n]*)", box)
    if line is None:
        return None
    if numbers := re.search(r"Start date\|\d{4}\|(\d+)\|(\d+)", line[1], flags=re.I):
        return int(numbers[1]), int(numbers[2])
    if words := re.search(r"(\d{1,2}) ([A-Z][a-z]+)", line[1]):
        return datetime.strptime(words[2], "%B").month, int(words[1])
    return None


def read_scores(text):
    """Return {(month, day): {(runs, wickets), ...}} with every innings of that day."""
    scores = {}
    for box in re.split(BOX, text, flags=re.I)[1:]:
        found = re.findall(r"\|\s*score[12]\s*=\s*(\d+)(?:/(\d+))?", box)[:2]
        if (day := read_day(box)) and found:
            scores.setdefault(day, set()).update((int(r), int(w or 10)) for r, w in found)
    return scores


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    innings = pd.read_parquet(INNINGS)
    equal = found = 0
    for (league, season), title in PAGES.items():
        scores = read_scores(read_page(title))
        ours = innings[(innings["league"] == league) & (innings["season"] == season)]
        listed = [row for row in ours.itertuples() if (row.date.month, row.date.day) in scores]
        wrong = [
            row
            for row in listed
            if (row.total, row.wickets) not in scores[row.date.month, row.date.day]
        ]
        found, equal = found + len(listed), equal + len(listed) - len(wrong)
        print(f"{league} {season}: {len(listed)} of {len(ours)} on Wikipedia, {len(wrong)} differ")
        for row in wrong:
            print(f"   {row.date:%Y-%m-%d} {row.batting_team} {row.total}/{row.wickets}")
        time.sleep(PAUSE_SECONDS)
    print(f"All seasons: {equal} of {found} scores are equal")


if __name__ == "__main__":
    main()

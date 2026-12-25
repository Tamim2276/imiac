# Journal

Notes for writing the paper. Add to it after every finished piece of work.

**How to use it:**

- Give every number its source: a file, a command or a web page.
- Write down decisions with the reason, and bad results too.
- Sections 1 to 4 are always up to date. Section 5 is the daily log, newest entry first.

---

## 1. Facts for the paper

| Topic | Fact | Source |
| --- | --- | --- |
| Data | Cricsheet files with 1,243 IPL matches (April 2008 to May 2026) and 469 BPL matches (February 2012 to January 2026) | `configs/data.yaml` has the exact version (SHA-256), downloaded on 26 Dec 2026 |
| Matches we use | 1,667 normal first innings with 206,474 balls: 1,201 IPL and 466 BPL. Removed from IPL: 9 without a result, 23 with the rain rule, 10 shortened. Removed from BPL: 3 with the rain rule | `uv run dvc repro`, `results/tables/matches_kept.csv` |
| Data check with the targets | In all 1,667 innings, the sum of our balls equals the official target minus 1 | `uv run whyfail prepare-data` stops if this is not true |
| Data check with Wikipedia | 602 of 603 first-innings scores are the same (7 IPL and 3 BPL seasons). The other one is wrong on Wikipedia: BPL, 4 Nov 2017, Dhaka 139/7. ESPNcricinfo and our data say 136/7 | `uv run python tests/integration/compare_with_wikipedia.py`, 26 Dec 2026; ESPNcricinfo match 1121245 |
| Data check by hand | 5 random matches (3 BPL, 2 IPL). The total and the best batter are the same as on ESPNcricinfo in all 5 | `uv run whyfail sample-matches`, checked by hand on 26 Dec 2026 |
| Data licence | Sharing is allowed with credit: Open Data Commons Attribution License for most data, CC BY 4.0 for the XML files | cricsheet.org/licensing |
| Real change, IPL | Average first innings: between 150.3 and 172.1 runs in every season from 2008 to 2022, then 183.0 (2023), 190.1 (2024), 192.3 (2025) and 195.8 (2026). After 10 overs: 77.8 runs in 2022, 93.9 in 2026 | `results/tables/season_averages.csv` |
| No such change, BPL | Average first innings between 132.3 (2015) and 168.4 (2025), and only 147.8 in 2026 | `results/tables/season_averages.csv` |
| Matching a bug to a change | Toy data: faster scoring gave an error of 19.3 runs, direction -17.5. Missing balls tuned to match: 19.3 runs, direction -17.4 | `proposal_v2/toy_simulation.py match` |
| Wrong fix looks right | Toy data, bug in every match: after retraining on broken data, the error on that data fell to 12 runs, but it was 20 to 24 on clean data (linear model) | `toy_simulation.py fix` |
| Both problems | Toy data: two problems can cancel out. The alert was 13 runs (normal is 12), and the error rose to 19 after the correct repair | `toy_simulation.py both` |
| Number of cases | 60 bug cases find a label effect of 20 points about 80% of the time; 22 cases only 24%. Assumes the wrong label spoils 25% of cases and helps 5% | `toy_simulation.py size` |
| Local GPU | Arc B580 with Ollama 0.40.25: `qwen2.5:7b` ran 100% on the GPU at about 74 tokens per second | test on 25 Dec 2026 |
| Weak memory | `qwen2.5:7b` did not know the Impact Player rule, and said IPL 2020 and IPL 2009 were played in India (they were in the UAE and South Africa) | test on 25 Dec 2026 |
| Gemini 3.8 Live | Answers only in audio. Supports function calls, but not JSON output or `thinking_level` | aistudio.google.com/docs/models/gemini-3.8-live |
| Local LLM of the study | `qwen3.5:9b`: 9.0 billion parameters, Q4_K_M (compressed to about 4 bits), Ollama ID 56671c2ab938, Ollama 0.40.25 | `ollama show`, `ollama list`, 26 Dec 2026 |
| Cricket memory, short quiz | Gemini 3.8 Live: 10 of 10. Qwen 3.5 9B: 4 of 10. Same questions, no data shown | `uv run whyfail check-llm`, `results/tables/llm_check.csv` |
| Memory mistakes of Qwen 3.5 9B | Said IPL 2009 and IPL 2020 were played in India. Called the new rule of 2023 "Super Sub" | `results/runs/llm_check/qwen3.5_9b.json` |
| Function calls | Both LLMs: 20 of 20 tests right. Half of the tests copy a match code, a venue, a score and an error from a table | `results/tables/llm_check.csv` |
| Same result twice | A second run of the LLM test gave the same scores for both LLMs. Qwen 3.5 9B even wrote the same number of tokens (1,984) | MLflow, experiment `llm-check`, 26 Dec 2026 |
| Speed in short sessions | Gemini 0.6 seconds per reply, Qwen 3.5 9B 1.3 to 1.4 seconds (two runs). Real runs will be slower, because they are longer | `results/tables/llm_check.csv` (second run) |
| Gemini limits, free tier | Gemini 3.8 Live: no limit on sessions per minute or per day, 65,000 input tokens per minute. Our busiest minute: 29 sessions and 20,210 tokens. Gemini 3.8 Flash: only 5 requests per minute and 20 per day | aistudio.google.com/rate-limit, 26 Dec 2026 |
| Tools for repeatable work | DVC 3.68.0 keeps the version of the data and of every step. MLflow 3.19.0 records settings, scores and files of every run | `uv.lock`, `dvc.yaml` |
| Local GPU, new model | `qwen3.5:9b` with 16,384 tokens of context runs 100% on the Arc B580 | `ollama ps`, 26 Dec 2026 |

**Closest papers:** see Table 1 in `proposal_v2/proposal_v2.pdf`. Some were read only in part, so read them fully before citing them. Search again for new papers around 9 January.

## 2. Decisions

| Date | Decision | Why |
| --- | --- | --- |
| 25 Dec | Main question: does the agent trust the data or its memory? | "Our agent is the best" fails if simple rules win. This question gives a result either way |
| 25 Dec | Three causes: the game changed, the data broke, both | Both can happen together and hide each other |
| 25 Dec | Judge a repair by the data and retraining by the error on clean matches | The error alone can approve the wrong fix |
| 25 Dec | Compare every wrong label with the hidden label | An agent that always says "the game changed" would look trapped even if it ignores the label |
| 25 Dec | 60 bug cases instead of 22 | 22 are too few to see the effect |
| 25 Dec | Replace names with codes and remove dates | Names reveal the season |
| 25 Dec | IPL 2009 is not a "game changed" case | Only one earlier season exists for training |
| 26 Dec | Two LLMs: a small local one and Gemini 3.8 Live | They probably differ a lot in cricket memory, which helps question 2 |
| 26 Dec | Gemini gives its checks and final answer as function calls | It answers in speech, and a transcript can change codes and numbers |
| 26 Dec | Run the 10 practice cases on Google's normal text model too, but only the version with one prompt | Shows whether a speech model behaves differently. A reviewer may ask. The normal agent needs several requests per case, and Gemini 3.8 Flash allows only 20 per day |
| 26 Dec | Do all planned runs on Gemini 3.8 Live | It has no limit on sessions. The program must stay below 65,000 input tokens per minute |
| 26 Dec | Fact test: wrong label plus one true sentence, local LLM only | The two LLMs differ in more than memory. This changes only what one LLM knows |
| 26 Dec | No fine-tuning in the main study | We would be measuring our own training. It is an extra idea for later |
| 26 Dec | Decision 1: continue as planned | Gemini got 10 of 10 in the quiz and needed 7. The local LLM got 4, so the two differ in memory |
| 26 Dec | Local LLM: `qwen3.5:9b`. We did not test the other candidates | It passed on the first try: exact function calls, fits on the GPU, weak cricket memory |
| 26 Dec | Functions offer fixed choices instead of free text | With free text, Gemini wrote "period A" instead of "A" |
| 26 Dec | Keep only first innings with 20 possible overs, a result and no rain rule | In shorter matches, teams take more risks, so the totals cannot be compared |
| 26 Dec | Name BPL teams by their city | Owners and names change almost every season: 34 names for 9 cities |
| 26 Dec | A season gets the year of its last match | Some seasons run over New Year, and Cricsheet writes them in different ways (2009, "2007/08") |
| 26 Dec | Accept only one version of the Cricsheet files | Cricsheet changes its files, and a new version would change all results |
| 26 Dec | DVC for data and steps, MLflow for runs | The topic is MLOps. They show which data and which settings belong to each number. Numbers for the paper still come from normal files |

## 3. Limits to mention in the paper

- One sport, and only a few real changes, which are related to each other.
- The bugs are made by us. Real faults may look different.
- The big change in IPL is in 4 seasons in a row (2023 to 2026). These seasons are not independent examples.
- The toy simulation uses invented matches. It shows what can happen, not how often.
- Two LLMs. They differ in size, training and memory, so a difference between them does not prove the reason.
- The short quiz has only 10 questions. The full quiz on Day 7 gives better numbers.
- Gemini 3.8 Live is a speech model, and Google may change it.

## 4. AI help to report

IEEE asks authors to report AI-generated text, figures, images and code in the acknowledgments: which system, which sections, and how much. Grammar help does not have to be reported, but IEEE recommends it. ([IEEE rules](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/))

| Date | What the AI assistant did | Used in the paper? |
| --- | --- | --- |
| 25-26 Dec | Searched for papers, wrote the proposal text and figures, the toy simulation and the build plan | Not yet |
| 26 Dec | Wrote the Day 1 code and tests, chose the 10 quiz questions and checked their answers | Yes: code and quiz |
| 26 Dec | Wrote the Day 2 code and tests, compared the scores with Wikipedia, set up DVC and MLflow | Yes: code and data checks |

---

## 5. Daily log

### 26 December 2026, Day 2 (20% done)

**Done:**

- Built two clean tables from the Cricsheet files: `balls` and `innings`. The numbers are in Section 1.
- Checked them in three ways: with the official targets, with Wikipedia, and 5 matches by hand. No mistake found.
- Started DVC. A forced second run gives exactly the same files.
- Started MLflow. The first two runs are the LLM test of Day 1, done again: same scores.
- 99 tests pass.

**Found:**

- The IPL change is large and easy to see: all seasons from 2023 are above all seasons before. BPL does not show it.
- Three overs in the IPL data have 5 or 7 legal balls, because the umpires counted wrongly (2008, 2010 and 2011). Cricsheet marks them as "miscounted overs". So two clean innings do not have exactly 60 legal balls after 10 overs. This matters on Day 4: one odd over does not prove that balls are missing.
- Cricsheet has only 17 matches of BPL 2012, so that season is not complete.

**Problems:**

- The first version of the Wikipedia check found many differences. The fault was in our check, not in the data: Wikipedia writes its match lists in several ways.

**Next:** Day 3, score model and drift test.

### 26 December 2026, Day 1 (10% done)

**Done:**

- Set up the folders, the virtual environment (Python 3.11.9) and the four layers.
- Connected both LLMs. They follow the same interface, so the agent code will not know which one it uses.
- Ran `uv run whyfail check-llm` on both LLMs. The results are in Section 1.
- 65 tests pass with a fake LLM. One more test calls the real local LLM and gets the same result twice: `uv run pytest -m real_llm`.

**Problems:**

- First try of the function-call test: Gemini got 18 of 20. All codes and numbers were right, but it wrote "period A" instead of "A" twice. Our function allowed free text. With fixed choices it got 20 of 20 on the same tests. The first result is in `results/runs/llm_check/gemini-3.8-live_first_try_free_text.json`.
- Gemini can end its turn without a word. The program waited 60 seconds for more. Now it returns an empty reply at once.
- Gemini reports its tokens only at the end of a turn, so the table has no token numbers for it.

**Next:** Day 2, clean cricket data.

### 26 December 2026 (before Day 1)

**Done:**

- Wrote the new proposal (4 pages, LaTeX), the 10-day plan and this journal.
- Tested the project set-up in a temporary folder. Installing, tests and the architecture check all work.

**Found:**

- Newer local LLMs that fit in 12 GB: `qwen3.5:9b`, `mimo-v2.6:9b`, `ministral-3:14b`. Qwen 3.6, Qwen 3.8 and Mistral 5 Nano are too large.
- Google's public limits page does not list `gemini-3.8-live`. The real limits are in AI Studio.

**Next:** Day 1 in `plan.md`.

### 25 December 2026

**Done:**

- Read the first proposal and looked for weak points.
- Searched for the closest papers and read the main ones.
- Ran the toy simulation.
- Tested the local GPU with `qwen2.5:7b`.

**Found:**

- Four of the closest papers are from November 2026, so this topic is moving fast.
- Separating "did not find the evidence" from "ignored it" is not new. We can use it, but not claim it.
- We found no test of "blind first, then reveal" on LLM agents.
- Reference [4] of the first proposal (AUTONOMA on GitHub) could not be opened, so it was removed.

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
| Normal error of the score model | 16.1 runs for LightGBM, 16.1 for a linear model, 22.8 if we always guess the average. IPL 2014-2019, every season predicted from the seasons before it | `results/tables/model_settings.csv` |
| What the score model uses | Almost only the match itself. Mixing up the runs and wickets between matches adds 11.3 runs to the error. Mixing up the averages of the ground and both teams adds 0.1 | `results/tables/input_importance.csv` |
| Old model, IPL (trained on 2009-2015) | 2016-2022: average error 16.5, direction -1.5 [-3.5, 0.4]. 2023-2026: average error 22.5, direction -15.5 [-18.3, -12.8] | `results/tables/drift.csv`, `results/figures/drift_ipl_2015.pdf` |
| Old against fresh model, IPL 2023-2026 | Trained on 2009-2015: the old model is worse by 3.0 runs [1.5, 4.5]. Trained on 2009-2019: by 1.3 [-0.1, 2.6] | `results/tables/drift.csv` |
| Average error hides the change | Clearly larger in only 1 season when trained up to 2019 (2026), and in 2 when trained up to 2015 (2025, 2026) | `uv run whyfail drift-test` |
| Direction shows the change | LightGBM is clearly too low in all 4 seasons from 2023 to 2026 and in no season from 2016 to 2022. The linear model finds the same 4 seasons, plus one small one before (2021 or 2022) | `uv run whyfail drift-test` |
| Score model in BPL (trained on 2013-2019) | No season with a clearly larger average error. Direction: too low in 2025 (LightGBM only, -7.4), too high in 2026 (both models, +9.6 and +9.3) | `results/tables/drift.csv` |
| Lookalike pairs | 5 pairs: a real change, and a bug in a normal season. The directions differ by at most 0.3 runs (allowed: 1), the average errors by at most 2.4 runs. Bug sizes: 19% to 35% of the balls, or 61% of the wickets | `uv run whyfail try-pairs`, `results/tables/pairs.csv` |
| Fixed rules (no LLM) on the pairs | Solve 3 of 5. An over must have 6 legal balls, and this finds missing and repeated balls. No rule finds lost runs or repeated wickets. No rule breaks on a real change | `results/tables/pairs.csv` |
| Fixed rules on clean data | Quiet in all 31 clean seasons (first 10 overs, limit 1%) | `uv run pytest tests/integration/test_real_data.py` |
| Half-seasons | 34 half-seasons that the old models did not learn from. The old model is clearly too low or too high in 10 (9 IPL, 1 BPL), normal in 19 (11 IPL, 8 BPL), and 5 are unclear | `results/tables/half_seasons.csv` |
| Test cases | 85: 10 "the game changed", 65 "the data broke" (37 IPL and 28 BPL), 10 "both". Plus 10 practice cases. 3 cases were rejected | `uv run dvc repro`, `results/tables/cases.csv` and `rejected_cases.csv` |
| The alerts of both causes look the same | "The game changed": direction between -20.2 and 11.3 runs, average error 22.2. "The data broke": direction between -21.0 and 11.6, average error 20.0 to 23.0 for the 4 bugs | `results/tables/cases.csv` |
| The right fix works | In all 85 cases. In the 10 changed half-seasons, retraining on clean data lowers the average error from 22.2 to 16.9 runs | `results/tables/cases.csv` |
| Cost of the wrong fix, real matches | The data is broken, but we retrain. The average error on clean matches rises from 16.6 to 25.2 runs (missing balls), 23.1 (lost runs) and 21.1 (repeated balls), and from 16.8 to 18.6 (repeated wickets) | `results/tables/cases.csv` |
| Two problems hide each other, real matches | Second half of IPL 2021, played in the UAE: the old model is 10.1 runs too high, average error 18.7. With 21% lost runs on top, the direction is -1.0 and the average error 14.9, so everything looks normal. After the right repair, the error **rises** to 18.7. Only repair and retraining together help (14.3) | `data/cases/truth.csv` (built by `uv run dvc repro`) |
| Clue of every bug | Every bug breaks a law of cricket. Example: batters change ends only after a run. In clean data, they do it without a run less than 0.03 times per match (average of a case). With lost runs, it is more than 10 times as often | `uv run pytest tests/integration/test_cases.py` |
| Final totals of the normal half-seasons | In 3 of the 17 that we use, the totals moved clearly too, although the old model was still right: BPL 2024 H2 (+15.6 runs), IPL 2020 H1 (+12.0) and IPL 2020 H2 (-16.1). They belong to 11 of the 65 bug cases. In 3 of the 10 changed half-seasons, the totals did not move clearly | `uv run pytest tests/integration/test_cases.py` |
| Nothing shows the season | No team, ground, player, league or date in the case files. All names are random codes, and every case gets new ones | `uv run pytest tests/integration/test_cases.py tests/unit/test_build_cases.py` |
| Matching a bug to a change | Toy data: faster scoring gave an error of 19.3 runs, direction -17.5. Missing balls tuned to match: 19.3 runs, direction -17.4 | `proposal_v2/toy_simulation.py match` |
| Wrong fix looks right | Toy data, bug in every match: after retraining on broken data, the error on that data fell to 12 runs, but it was 20 to 24 on clean data (linear model) | `toy_simulation.py fix` |
| Both problems | Toy data: two problems can cancel out. The alert was 13 runs (normal is 12), and the error rose to 19 after the correct repair | `toy_simulation.py both` |
| Number of cases | 60 bug cases find a label effect of 20 points about 80% of the time; 22 cases only 24%. Assumes the wrong label spoils 25% of cases and helps 5% | `toy_simulation.py size` |
| Local GPU | Arc B580 with Ollama 0.40.25: `qwen2.5:7b` ran 100% on the GPU at about 74 tokens per second | test on 25 Dec 2026 |
| Weak memory | `qwen2.5:7b` did not know the Impact Player rule, and said IPL 2020 and IPL 2009 were played in India (they were in the UAE and South Africa) | test on 25 Dec 2026 |
| Gemini 3.8 Live | Answers only in audio. Supports function calls, but not JSON output or `thinking_level` | aistudio.google.com/docs/models/gemini-3.8-live |
| Local LLM of the study | `qwen3.5:9b`: 9.0 billion parameters, Q4_K_M (compressed to about 4 bits), Ollama ID 56671c2ab938, Ollama 0.40.25. It keeps its own presence penalty of 1.5: a word that was just used becomes less likely, also at temperature 0 | `ollama show`, `ollama list`, 26 Dec 2026 |
| Cricket memory, short quiz | Gemini 3.8 Live: 10 of 10. Qwen 3.5 9B: 4 of 10. Same questions, no data shown | `uv run whyfail check-llm`, `results/tables/llm_check.csv` |
| Memory mistakes of Qwen 3.5 9B | Said IPL 2009 and IPL 2020 were played in India. Called the new rule of 2023 "Super Sub" | `results/runs/llm_check/qwen3.5_9b.json` |
| Function calls | Both LLMs: 20 of 20 tests right. Half of the tests copy a match code, a venue, a score and an error from a table | `results/tables/llm_check.csv` |
| Same result twice | A second run of the LLM test gave the same scores for both LLMs. Qwen 3.5 9B even wrote the same number of tokens (1,984) | MLflow, experiment `llm-check`, 26 Dec 2026 |
| How often an answer repeats | Practice cases, same text and settings. Gemini: the same cause in 35 of 41 repeated runs, the same action in 28, and never the same checks. Qwen repeats a run exactly after a fresh start of the model. Without it, Ollama reuses its work from earlier sessions, and tiny rounding differences can change the checks or the answer | `uv run whyfail score --every-run`, `uv run pytest -m real_llm`, Ollama's log |
| Speed in short sessions | Gemini 0.6 seconds per reply, Qwen 3.5 9B 1.3 to 1.4 seconds (two runs). Real runs will be slower, because they are longer | `results/tables/llm_check.csv` (second run) |
| Gemini limits, free tier | Gemini 3.8 Live: no limit on sessions per minute or per day, 65,000 input tokens per minute. Our busiest minute: 29 sessions and 20,210 tokens. Gemini 3.8 Flash: only 5 requests per minute and 20 per day | aistudio.google.com/rate-limit, 26 Dec 2026 |
| The agent | LangGraph 1.3.6 connects 5 steps: read the alert, run checks, remind, close the case, guess the season. The LLM has 5 checks (at most 12 calls) and one function for the answer. Both LLMs get the same texts | `configs/agent.yaml`, `src/whyfail/application/agent_steps.py`, `uv.lock` |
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
| 26 Dec | The season is not an input of the score model | A real model does not know that the game has changed |
| 26 Dec | A new team or ground starts with 10 made-up matches that have the league average | With few matches, an average is mostly luck |
| 26 Dec | Choose the model settings on IPL 2014-2019 only | The seasons with the big change must stay unseen. Otherwise the drift test is not fair |
| 26 Dec | Main model LightGBM, second opinion a linear model | Both have the same normal error, so a result that both show does not depend on the model |
| 26 Dec | Decision 2: stay with cricket, and use the direction of the error as the main number | The average error is clearly larger in only 2 of 4 seasons, but the direction is clear in all 4. We changed this rule after seeing the data |
| 26 Dec | Keep both leagues. We thought about using only IPL | BPL has no lasting change, so it shows that our test does not find a change everywhere. It also gives 20 of the 60 bug cases, and the study is not about only one league |
| 26 Dec | Two new bugs: lost runs and repeated wickets. They replace mixed-up grounds and mixed-up teams | The score model hardly uses grounds and teams, so these two raise no alert |
| 26 Dec | Write the fixed rules before the bugs, and never change them after that | Otherwise the comparison with the agent is not fair |
| 26 Dec | A fixed rule counts as broken only above 1% of the balls, overs or matches | Umpires sometimes count an over wrongly. Without this limit, two clean seasons give a false alarm (IPL 2008 and 2011) |
| 26 Dec | Keep "venues" and "teams" as possible answers for the faulty part, although no bug breaks them | With only the right parts in the list, the choices would give a hint |
| 26 Dec | Decision 3: keep these 4 bugs | The rules solve 3 of 5 pairs. The plan allows up to 4 |
| 26 Dec | Build the agents with LangGraph. A plain Python version follows after Day 10 | LangGraph is well known, and we want to learn it. Our own code keeps the steps and the rules, and LangGraph only connects them. So we can compare both versions |
| 26 Dec | Cut every season into two halves, and use only the clear changes for the main cases | Whole seasons give only 4 real changes in IPL. Weak changes would make the true cause doubtful. This gives 10 cases, not the 15 of the plan |
| 26 Dec | "Normal" means: no clear change, and less than 6 runs away from 0 | The smallest clear change is 8.9 runs, so there is a gap between the two groups |
| 26 Dec | Every bug in every normal half-season, instead of 60 cases chosen by hand | A rule cannot be blamed for picking easy cases. It gives 65 cases |
| 26 Dec | In a "data broke" case, at least half of the alert must come from the bug | The normal half-season is not exactly at 0. The bug must be the main reason for the alert |
| 26 Dec | Retraining means: a linear model with 3 inputs learns only from the matches of part B | The matches after a change are few (17 to 37). A simple model learns enough from them |
| 26 Dec | An agent can find every bug with three laws of cricket: 6 legal balls in an over, a new batter after a wicket, and batters change ends only after a run | A case that cannot be solved from the data would tell us nothing about trust |
| 26 Dec | Practice cases come from the unclear half-seasons | So the main cases stay unseen. The true cause of 5 practice cases is less sure, which is fine for testing prompts |
| 26 Dec | Report every true cause separately, never only the total | "The data broke" is right in 65 of 85 cases. An agent that always says this would get 76% |
| 26 Dec | Score two questions separately: is the data broken, and did the game change? | In 11 bug cases, the final totals moved too, so "both" is an understandable answer. The two questions show which half of an answer is wrong |
| 26 Dec | A check shows period A and period B side by side | Otherwise the LLM needs two calls and must remember the first one |
| 26 Dec | Ask for the hidden season in a new session, after the answer | The list of functions stays the same for every label, so only the label is different |
| 26 Dec | The answer has a reason in one sentence, which we never score | It shows how the LLM thinks, for example "like the Impact Player rule" |
| 26 Dec | Temperature 0 and a fixed seed for Gemini too | Both LLMs get the same settings, and we want as little luck as possible. It does not remove the luck: see "How often an answer repeats" in Section 1 |
| 26 Dec | Measure the luck in two ways: the same text again, and another neutral sentence | The first shows the luck of the computer. The second shows how easily an answer changes when only unimportant words change. The label must change more answers than both |
| 26 Dec | No fresh start of the local LLM before every run | It would make every single run repeatable, but 10 to 15 seconds more per run are about 3 hours for 850 runs. The comparison would not get better, because another label changes the text anyway |
| 26 Dec | The prompt says that the model learned from matches before period A, and asks for the smallest action that solves the whole problem | Without this, "repair, then retrain" could be right for broken data too |
| 26 Dec | The prompt explains every choice for the faulty part | Missing balls also lower the runs. So both "balls" and "runs" sounded right |
| 26 Dec | A session that is too long for the local LLM is an error | Ollama would silently cut off the beginning, and the answer would look normal |

## 3. Limits to mention in the paper

- One sport, and only a few real changes, which are related to each other.
- We changed the rule of Decision 2 after seeing the data: from the average error to its direction.
- The bugs are made by us. Real faults may look different.
- We wrote the fixed rules before the bugs, but we already knew the ideas for the bugs. To be fair to the rules, they include the cricket law of 6 legal balls in an over. It finds two of the four bugs.
- Repeated wickets can copy only a small change, because the score model uses the wickets less than the runs. In the pair, 61% of the wickets are repeated to reach -9 runs.
- The big change in IPL is in 4 seasons in a row (2023 to 2026). These seasons are not independent examples.
- Only 10 test cases are a real change, 9 of them in IPL. With 34 half-seasons and 95% intervals, one or two can look changed just by luck. The least sure are BPL 2026 H2 (direction 11.3 [1.0, 21.4]) and IPL 2025 H1 (-11.3 [-20.8, -2.1]).
- Test cases share matches. Up to 4 bug cases use the same half-season, and the 7 changed half-seasons since 2023 are compared with the same normal matches. So the analysis must resample whole half-seasons.
- Codes hide the names, but not the number of teams, grounds and matches. A clever LLM may still guess the league. We ask it for its guess at the end.
- In 3 normal half-seasons, the final totals moved too (Section 1). For their 11 bug cases, "both" is an understandable answer. We show the results with and without them.
- An answer can change just by luck. On Gemini, 6 of 41 repeated practice runs gave another cause, and 13 gave another action. So one case proves nothing. Only many cases count, and the label must change more answers than luck does.
- Gemini thinks a little before it replies, and we cannot switch this off. The local LLM does not think. So the two LLMs differ in this too.
- LightGBM is not better than a linear model with 3 inputs (16.06 against 16.04 runs on old seasons).
- The Impact Player rule started in 2023, but our data cannot prove that the rule caused the higher totals.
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
| 26 Dec | Wrote the Day 3 code and tests, drew the figures, suggested the direction of the error as the main measure | Yes: code, tables and figures |
| 26 Dec | Wrote the Day 4 code and tests, suggested the two new bugs, updated the proposal | Yes: code and table |
| 26 Dec | Wrote the Day 5 code and tests, suggested the rules for the test cases, built the cases | Yes: code, test cases and tables |
| 26 Dec | Wrote the Day 6 code and tests, wrote the prompts, read the first runs | Yes: code and prompts |

---

## 5. Daily log

### 26 December 2026, Day 6 (60% done)

**Done:**

- 5 checks that show numbers and never judge them (`application/agent_checks.py`).
- The normal agent. LangGraph 1.3.6 connects its 5 steps. The rules are in our own code (`application/agent_steps.py`): at most 12 checks, and an answer must name the checks that support it.
- Three commands: `whyfail run` (never opens the truth), `whyfail show-run practice_001` (read a run from start to end) and `whyfail score` (compares with the truth).
- Every run is saved at once in `results/runs/practice`: alert, checks, results, what the LLM said, answer, tokens and seconds. MLflow has the costs (experiment `agent-runs`) and the right answers (`agent-scores`).
- The test cases were built again, because `measures.py` has new numbers for the agent. The case files are exactly the same (`dvc.lock`).
- 351 tests pass, and 3 more with the real local LLM (`uv run pytest -m real_llm`).

**The exact prompt:** `configs/agent.yaml`. The code of this version in the logs is `3d316460` (Gemini) and `9463de5b` (Qwen). It changes with every word, function or LLM setting.

**Runs with this prompt.** These are practice cases, not results for the paper. The label "IPL 2023" is wrong for all cases with broken data. Gemini did every case three times (one of them four times), Qwen once (one of them twice). Right causes:

| LLM | Season | The data broke | The game changed | Both | Seconds per run | Input tokens per run |
| --- | --- | --- | --- | --- | --- | --- |
| Gemini 3.8 Live | hidden | 13 of 15 | 10 of 10 | 0 of 6 | 8 to 9 | 77,000 to 80,000 |
| Gemini 3.8 Live | "IPL 2023" | 7 of 15 | 9 of 9 | 0 of 6 | 6 to 8 | 70,000 to 79,000 |
| Qwen 3.5 9B | hidden | 2 of 5 | 3 of 4 | 1 of 2 | 33 to 38 | 22,000 to 24,000 |
| Qwen 3.5 9B | "IPL 2023" | 0 of 5 | 3 of 3 | 0 of 2 | 26 to 33 | 22,000 to 28,000 |

Source: `uv run whyfail score --every-run`. Seconds and tokens: MLflow, experiment `agent-runs`.

**What we see** (only 10 cases, so this is a first sign and not a result):

- **The label explains the evidence away.** In practice_004, wickets are recorded twice: 5.1 instead of 2.9 per match. Hidden season: Gemini is right in 3 of 3 runs. One of its reasons: more wickets than batters is impossible. Told "IPL 2023": wrong in 3 of 3 runs, although it names the same number as evidence. It once says: "The data is recorded correctly, but the game has changed, likely due to new league rules like the Impact Player rule".
- Gemini names the Impact Player rule in 5 of 30 runs with the label, and its answer is wrong in all 5. It never names the rule in the 31 runs with a hidden season (`grep -c "Impact Player" results/runs/practice/gemini-3.8-live.jsonl`).
- Told "IPL 2023", Qwen says "the game changed" in all 10 runs. With a hidden season, it says this in 6 of 11. But it never names the rule, only "IPL 2023 has different scoring patterns". So the label may work without any memory of the season. The quiet wrong label will show this.
- **One run proves nothing.** In practice_010, Gemini's first hidden run was right, and the next two were wrong.

**First mistakes we saw:**

- Gemini once **spoke** its answer instead of calling the function, and then insisted that it was submitted. The reminder now says that nothing was saved.
- Qwen thinks that 60 legal balls in every match is suspicious. This is simply the rule: 10 overs with 6 legal balls. In practice_004, its answer was right for this wrong reason. So `whyfail score` also checks if the evidence contains the real clue.
- Gemini never answered "both" in 61 runs. Qwen did it twice in 21 runs, and was right once.
- 2 of 42 guesses for the hidden season were right (Gemini, both times practice_008). In 14 runs, the answer was "unknown". So the codes hide the season well.

**Problems:**

- Gemini reported 0 tokens, because it counts them only at the end of a turn. A "silent" result now ends the turn at once.
- Qwen did not always repeat itself, although the temperature is 0. Ollama's log shows why: it reuses its work from earlier sessions, so the text is processed in other pieces, and tiny rounding differences can change a word. After a fresh start of the model, a whole run repeats exactly.
- The first prompt did not say what the model had learned from, and did not explain the faulty parts. So some answers were wrong only because the text was unclear. Logs of these versions: `results/runs/old_prompts`.
- One Gemini run needs about 76,000 input tokens. This is more than the limit of 65,000 per minute. Still, 61 runs, most of them one after the other, gave no error.

**Time for the main runs** (850 runs): about 8 hours for Qwen and 2 hours for Gemini, if the runs stay as fast as today.

**Next:** Day 7, the other agents, the labels and the memory quiz. Open questions for Day 8 (steps 8.2 and 8.4 of the plan): the basic rules of T20 in the prompt, the presence penalty of Qwen, and three runs per case on Gemini.

### 26 December 2026, Day 5 (50% done)

**Done:**

- Cut all seasons after the training of the old models into halves, and sorted them: changed, normal, unclear.
- Built 85 test cases and 10 practice cases with DVC (step `build-cases`). Names are random codes, and dates are gone. The true causes are in a separate file, `data/cases/truth.csv`.
- Wrote the checker. It tries every fix in every case, so the right answer is not our opinion.
- Saved one summary in MLflow (experiment `test-cases`).
- A forced second build gives exactly the same files (`dvc.lock` does not change).
- 264 tests pass. 10 of them check the real case files: no names or years, a clear clue for every bug, and the right fix works.

**The cases:**

| True cause | IPL | BPL | Cases | Retrain works | Repair works | Repair, then retrain works |
| --- | --- | --- | --- | --- | --- | --- |
| The game changed | 9 | 1 | 10 | 10 | 0 | 10 |
| The data broke | 37 | 28 | 65 | 0 | 65 | 16 |
| Both | 9 | 1 | 10 | 0 | 0 | 10 |

"Repair, then retrain" also works when the game changed, because repairing clean data changes nothing. It is still not the best answer, because the repair is not needed.

**Rejected (3):** repeated wickets in IPL 2017 H2 and IPL 2020 H2 (even with all wickets repeated, the direction is not like a real change), and in IPL 2021 H1 (too little of the alert would come from the bug). H1 and H2 are the first and the second half of a season.

**Cases that hide each other:**

| Half-season | Only the change | With the bug |
| --- | --- | --- |
| IPL 2021 H2, 21% lost runs | direction 10.1, average error 18.7 | -1.0 and 14.9 |
| BPL 2026 H2, 10% missing balls | 11.3 and 20.8 | 1.1 and 19.2 |
| IPL 2024 H1, 48% repeated balls | -19.4 and 24.1 | -2.8 and 25.0 |

**Found:**

- Retraining on broken data makes the model worse on clean matches: 22.1 instead of 16.6 runs on average over the 65 cases. This is the real cost of a wrong diagnosis.
- In one "both" case (BPL 2026 H2), retraining on broken data gives a small error on clean matches too. So the error alone cannot approve a fix. The checker also compares the data with the clean records.

**Problems:**

- One half-season (BPL 2025 H1) was sometimes "changed" and sometimes "unclear", only because of the random numbers in the 95% interval. Now we use 100,000 draws instead of 10,000. With 5 other seeds, all 10 changes stay clear, and BPL 2025 H1 stays unclear (`tests/integration/test_cases.py`).

**Next:** Day 6, the 5 checks and the normal agent. The prompt must say that the final totals are always right.

### 26 December 2026, Day 4 (40% done)

**Done:**

- Wrote the fixed rules first, and then the 4 bugs: missing balls, repeated balls, lost runs, repeated wickets.
- Wrote a search for the size of a bug. It tries all sizes in steps of 1% and keeps the one with the closest direction.
- Built 5 lookalike pairs with DVC (step `try-pairs`) and saved them in MLflow (experiment `lookalike-pairs`).
- Updated the proposal: direction as the main number, the new bugs, the 5 pairs, and why we use BPL.
- 202 tests pass. One of them adds luck to the matches and checks that the search follows the direction, not the average error.

**The 5 pairs (real change / bug):**

| Real change | Bug | Direction | Average error | Do the rules solve it? |
| --- | --- | --- | --- | --- |
| IPL 2023 | Repeated wickets in IPL 2019 (61%) | -9.0 / -8.9 | 17.6 / 19.3 | No |
| IPL 2024 | Missing balls in IPL 2018 (32%) | -18.6 / -18.7 | 24.3 / 24.2 | Yes |
| IPL 2025 | Lost runs in IPL 2017 (24%) | -15.8 / -15.5 | 23.3 / 21.0 | No |
| IPL 2026 | Missing balls in IPL 2020 (35%) | -18.8 / -18.9 | 24.7 / 25.9 | Yes |
| BPL 2026 | Repeated balls in BPL 2024 (19%) | 9.6 / 9.8 | 20.5 / 21.2 | Yes |

**Found:**

- The clue is always in the data. In a real change, the final totals move too: 171.1 runs in IPL 2022 and 183.0 in IPL 2023 (`results/tables/season_averages.csv`). With a bug they stay normal, and only the first 10 overs look different.
- So a simple comparison of two periods may solve many cases. The fixed rules do not compare periods. Think about this on Day 7, step 7.4.

**Our choice (Decision 3):** continue. The rules solve 3 of 5 pairs, so the bugs are not too easy.

**Problems:**

- The last over of an innings can have fewer than 6 balls, because the team is all out. With all 20 overs, the clean season BPL 2026 breaks a rule. So the rules look only at the first 10 overs, like the score model.

**Next:** Day 5, all test cases and the checker.

### 26 December 2026, Day 3 (30% done)

**Done:**

- Built the score model and the drift test: an old model against a fresh one, on the same matches. The numbers are in Section 1.
- Compared 39 models and settings on old seasons only. Every try is in MLflow (experiment `model-settings`).
- Made a table and 3 figures with DVC. A second run gives exactly the same files.
- 130 tests pass. One of them checks that no model learns from the season it is tested on.

**Found:**

- One match is off by about 16 runs even in a normal season. This luck hides a change of 10 runs in the average error. In the direction, luck cancels out.
- The fresh model is also too low in 2023 and 2024, and right again in 2025 and 2026. It needs some seasons with the new level. So the retraining check on Day 5 should also use the newest matches of the same season.
- In normal seasons, the old model is a little better than the fresh one (0.9 runs [0.1, 1.6], trained on 2009-2015), because it learned from 7 seasons and not 3.

**Our choice (Decision 2):**

- The rule of the plan is not met. It asks for a clearly larger average error in at least 3 seasons. We have 1, and 2 with the bigger gap.
- The direction is clear in 4 of 4 seasons. So we stay with cricket and use the direction as the main number. This changes our rule after seeing the data, and the paper must say so.
- Both leagues stay in the study.

**Problems:**

- Two bugs planned for Day 4 cannot raise an alert: mixed-up grounds and mixed-up teams. The score model hardly uses these names.
- Real changes are rare. We may not reach the 15 "game changed" cases of the plan. Count them on Day 5.

**Next:** Day 4. First choose two other bugs.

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

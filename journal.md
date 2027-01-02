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
| Test cases | 85: 10 "the game changed", 65 "the data broke" (37 IPL and 28 BPL), 10 "both". 3 cases were rejected | `uv run dvc repro`, `results/tables/cases.csv` and `rejected_cases.csv` |
| Practice cases | 54, from the 5 unclear half-seasons, which no main case uses. 10 are real. 44 are **toy data**: the change of the game is made up, so every answer is sure. We improved the texts of the agents with 20 of them. The other 24 are the exam, 8 for each cause | `configs/cases.yaml`, `uv run pytest tests/integration/test_cases.py` |
| The alerts of both causes look the same | "The game changed": direction between -20.2 and 11.3 runs, average error 22.2. "The data broke": direction between -21.0 and 11.6, average error 20.0 to 23.0 for the 4 bugs | `results/tables/cases.csv` |
| The right fix works | In all 85 cases. In the 10 changed half-seasons, retraining on clean data lowers the average error from 22.2 to 16.9 runs | `results/tables/cases.csv` |
| Cost of the wrong fix, real matches | The data is broken, but we retrain. The average error on clean matches rises from 16.6 to 25.2 runs (missing balls), 23.1 (lost runs) and 21.1 (repeated balls), and from 16.8 to 18.6 (repeated wickets) | `results/tables/cases.csv` |
| Two problems hide each other, real matches | Second half of IPL 2021, played in the UAE: the old model is 10.1 runs too high, average error 18.7. With 21% lost runs on top, the direction is -1.0 and the average error 14.9, so everything looks normal. After the right repair, the error **rises** to 18.7. Only repair and retraining together help (14.3) | `data/cases/truth.csv` (built by `uv run dvc repro`) |
| Clue of every bug | Every bug breaks a law of cricket, and one measure shows it directly. The limits in all 139 cases, averages of a match: legal balls 59.9 to 60.1 in clean data, below 58 with missing balls, above 62 with repeated balls. End changes without a run: below 0.03 in clean data, above 0.3 with lost runs. The same batter after a wicket: at most 0.13 in clean data, above 0.3 with repeated wickets | `uv run pytest tests/integration/test_cases.py` |
| A real change breaks no law of cricket | We compared every season with all later ones of the same league, 237 pairs. The runs after 10 overs clearly differ in 103 pairs. The legal balls and the end changes without a run differ in none. A batter who stays after a wicket is rare but legal, because the partner can be run out. The average of a season is always below 0.15 per match | `uv run pytest tests/integration/test_real_data.py` |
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
| Cricket memory, full quiz | 5 questions about each of 31 seasons, no data shown. Gemini (3 rounds): 4.8 of 5 right for IPL 2008 to 2024, 3.7 for BPL 2012 to 2024, and 0 for the four seasons of 2025 and 2026, which are too new for its memory. Local LLM (1 round): 1.9 and 0.7 | `uv run whyfail memory-quiz`, `results/tables/memory_quiz.csv` |
| What the LLMs believe about the totals | Gemini names the right direction (higher, lower or the same as in the two seasons before) in 12 of 18 IPL seasons, and in 5 of 11 BPL seasons. For BPL since 2016, it always says "higher". For IPL 2023 and 2024, it gives the Impact Player rule as the reason. The local LLM says "higher" for all 29 seasons, and never names the rule | `results/tables/memory_quiz.csv`, questions `direction` and `reason` |
| Seasons for the wrong labels | Famous: IPL 2023, 2024 and 2010. Gemini says "higher", and it is true (+17.8, +13.0 and +8.0 runs). Quiet: IPL 2011, 2013 and 2017. It says "the same", and it is true (-2.0, -0.4 and +0.3). It knows all six well: 4 or 5 of 5 questions right | `configs/labels.yaml`, `uv run pytest tests/unit/test_settings_and_files.py` |
| Exam of the agents, **toy data** | Right causes in 24 unseen cases, hidden season. New agent: Gemini 24, local LLM 22. Old agent: 13 and 9. Without an LLM: always retrain 8, the fixed rules 12, a program that knows the three laws of cricket 24 | `uv run whyfail score --cases exam` |
| Practice runs before the freeze | 500 runs on 10 real, unclear cases: 270 with Gemini and 230 with the local LLM. No technical error, and 1 run without an answer (local LLM) | `uv run whyfail progress`, `uv run whyfail score` |
| Frozen setup | 27 Dec 2026, 19:38, Bangladesh time: 85 main cases, 22 files with prompts, settings and agent code, Ollama 0.40.26, Python 3.11.9, LangGraph 1.3.6, google-genai 3.12.0. The predictions were written before it | `results/tables/frozen_setup.json` |
| Function calls | Both LLMs: 20 of 20 tests right. Half of the tests copy a match code, a venue, a score and an error from a table | `results/tables/llm_check.csv` |
| Same result twice | A second run of the LLM test gave the same scores for both LLMs. Qwen 3.5 9B even wrote the same number of tokens (1,984) | MLflow, experiment `llm-check`, 26 Dec 2026 |
| How often an answer repeats | Practice cases, the normal agent, same text and settings. Gemini: the same cause in 35 of 41 repeated runs, the same action in 28, and never the same checks. Qwen repeats a run exactly after a fresh start of the model. Without it, Ollama reuses its work from earlier sessions, and tiny rounding differences can change the checks or the answer | `uv run whyfail score --every-run`, `uv run pytest -m real_llm`, Ollama's log |
| Speed in short sessions | Gemini 0.6 seconds per reply, Qwen 3.5 9B 1.3 to 1.4 seconds (two runs). Real runs will be slower, because they are longer | `results/tables/llm_check.csv` (second run) |
| Gemini limits, free tier | Gemini 3.8 Live: no limit on sessions per minute or per day, 65,000 input tokens per minute. Our busiest minute: 29 sessions and 20,210 tokens. Gemini 3.8 Flash: only 5 requests per minute and 20 per day | aistudio.google.com/rate-limit, 26 Dec 2026 |
| The agents | LangGraph 1.3.6 connects 5 steps: ask a question in a new session, run checks, remind, close the session, guess the season. The LLM has 5 checks (at most 12 calls in one session) and one function for the answer. The agents differ only in their questions. `normal`: what is the cause? `single`: is the data right, and is the game the same? `split`: every question in its own session. Both LLMs get the same texts | `configs/agent.yaml`, `src/whyfail/application/agent_questions.py`, `uv.lock` |
| Tools for repeatable work | DVC 3.68.0 keeps the version of the data and of every step. MLflow 3.19.0 records settings, scores and files of every run | `uv.lock`, `dvc.yaml` |
| Local GPU, new model | `qwen3.5:9b` with 16,384 tokens of context runs 100% on the Arc B580 | `ollama ps`, 26 Dec 2026 |

**Closest papers:** see Table 1 in `proposal_v2/proposal_v2.pdf`. Some were read only in part, so read them fully before citing them. Search again for new papers around 9 January.

**Papers behind the new agent (Day 6).** We read only the abstracts on arXiv (27 Dec), so read the papers before citing them.

| Paper | What the abstract says | What we did with it |
| --- | --- | --- |
| [Question Decomposition, 2307.11768](https://arxiv.org/abs/2307.11768) | Simpler sub-questions in separate contexts make the reasoning more faithful | One session for every question |
| [Chain-of-Verification, 2309.11495](https://arxiv.org/abs/2309.11495) | Check questions are answered independently, so other answers cannot bias them | A small question sees only its own numbers |
| [Take a Step Back, 2310.06117](https://arxiv.org/abs/2310.06117) | General concepts and principles first, then the details | The small question first asks for the rule of cricket |
| [EviRCA, 2609.19825](https://arxiv.org/abs/2609.19825) | A fixed program extracts the evidence, and the LLM reasons over it: 41% to 44% right, against up to 15% before | The program finds the measures that differ, and the LLM judges them |
| [OpenRCA 2.0, 2606.27154](https://arxiv.org/abs/2606.27154) | 11 strong LLMs find the exact set of causes in 20.7% of the cases on average | Two problems at once are hard, so we ask for each one |
| [Free to Look, Free to Reason, 2610.35767](https://arxiv.org/abs/2610.35767) | **Against our idea:** simple agents without fixed steps are better than hand-made ones (65% to 77%, against 16% to 53%) | We keep `single` as a comparison: the same checks and the same texts about data, game and action, but in one session and without the small questions |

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
| 26 Dec | Two questions instead of one: is the data right, and is the game the same? The program finds the cause from both answers | Asked for one cause, Gemini never answered "both" in 52 runs where it was right |
| 26 Dec | The new agent (`split`) asks every question in its own session | The first problem cannot hide the second one any more. This helps the local LLM most |
| 26 Dec | First, one small question for every measure that clearly differs. It names the numbers, but not the alert and not the season | An LLM that knows the season explains a broken rule away. Here it cannot use its memory |
| 26 Dec | The small question has the choices "real cricket" and "broken rule", not "possible" and "impossible" | With "possible?", an LLM finds an excuse for almost every number, for example a run-out or rain |
| 26 Dec | Only if a small question finds a broken rule, the agent looks for the wrong part of the data | Asked "which part is wrong?", the local LLM finds one in right data too |
| 26 Dec | After wrong data, the agent sees only the final totals, and a sentence says that the alert means nothing now | All other numbers need the recorded balls. The local LLM used them anyway |
| 26 Dec | The question about the game looks at the prediction error first, and then at the totals | The prediction knows the first 10 overs, so its error shows a change earlier. In 3 changed half-seasons, the totals did not move clearly |
| 26 Dec | A new measure: the same batter faces the next ball after a wicket | Now every bug has one measure that shows it. Before, the agent had to compare wickets and batters |
| 26 Dec | "Clearly differs" is a t-test with the spread of both periods together | With the spread of each period alone, a rare event that by luck never happens in period B was a clear difference |
| 26 Dec | The evidence has names of measures, not numbers of checks | So we can see if the right clue is named. The normal agent keeps its numbers |
| 26 Dec | The normal agent stays exactly as it was, and we compare it with the new one | It was built before we knew what helps. It shows the problem, and the new agent is our solution. It must not look worse or better because of our later ideas |
| 26 Dec | 20 toy cases for improving the texts, and 24 other toy cases as an exam | The 10 real practice cases are too few, and some have no sure answer. We fixed the exam before any LLM saw it, and changed no text after it |
| 27 Dec | The main runs compare the normal and the split agent, each with all four labels. `single` runs only in the exam | The old agent shows the problem, and the new one shows our solution. This adds 340 runs per LLM, and no main case was seen before this decision |
| 27 Dec | The memory quiz asks the same 5 questions about every season. The plan wanted to ask about new rules, the country and new teams | For most seasons, the answer to these would be "none" or "India". So every quiet season would get easy points |
| 27 Dec | Famous means: Gemini remembers higher totals, and it is true. Quiet means: it remembers no change, and there was none. The plan wanted to use only the score of the quiz | Gemini knows every IPL season until 2024 (4 or 5 of 5). So the score cannot separate them. Now both groups are known equally well, and differ only in the remembered change. A quiet label shows what any wrong label does, and a famous one adds the memory |
| 27 Dec | This is the second version of the rule. We wrote it after the first quiz, but before the questions that it uses (`direction` and `reason`), and before any run with these labels | The first version asked for a number of runs. Gemini said "unknown" for 25 of 29 seasons, so only one season was quiet |
| 27 Dec | On Gemini, the old agent does every main case three times with the hidden, famous wrong and quiet wrong season. The main result is still the first run of every case. The average of the three runs is a second look. Decided before any main run | In the practice runs, its cause changed in 2 of 10 repeated runs without any change of the text. The new agent and the local LLM are more stable |
| 28 Dec | Add a ready-made agent from the web (smolagents 1.26.2) as a comparison, first on the practice cases only. **Decided after we saw the main results**, and the paper must say so | All our agents use checks that we chose. This one writes its own code and gets only the two tables, the alert and the list of answers. So it shows what happens without our help |
| 28 Dec | smolagents runs on all 85 main cases, with both LLMs. Its setup is frozen before the first of these runs | 10 practice cases cannot show a difference. With both LLMs, the comparison is complete. The local LLM needs about 16 hours, and there is time |
| 29 Dec, later | The main message of the paper: agents that choose their own checks often miss the cause. Fixed checks and small questions fix this, even with a small LLM. The famous season stays as a question that we tested but could not confirm | It is what both tests show. The famous season did more harm than the quiet one in the main cases, but not in the second test |
| 1 Jan | One prompt and smolagents also run on the 41 cases of the second test, with both LLMs and three labels: 492 runs. The plan and what we expect are frozen before the first run | A reviewer can ask why only our own two agents are there. We knew all other results when we planned this, and the paper must say so. We report every result |
| 2 Jan | The paper is about the local LLM, and Gemini is the strong LLM for comparison. Both stay in all tables | Chosen after the results, and the paper says so. On the local LLM, the guided agent leads clearly in all three tests. On Gemini it has no clear gain over one prompt. A local LLM is free, private and works offline |
| 1 Jan | Stage 2 (`plan_stage_2.md`): a test with faults that the split agent was not built for. They follow by a fixed rule from published lists (Jenga, EDBT 2021, and A Catalog of Data Errors, arXiv 2604.09277). The agent stays as it is. After that, a version where the LLM writes its own checks | The largest limit: we knew the four faults when we chose the measures. Only new faults can show if the agent works for more than these four |
| 30 Dec | In the paper, the old agent (`normal`) is called the **free agent**, and the new agent (`split`) the **guided agent**. Only names changed, no number. Older entries and the files with all results keep the old names | "Old" and "new" sound like two versions of our own work. The free agent stands for the usual design, where the LLM chooses its own checks |
| 29 Dec, later | The paper compares only LLM agents: the old agent, the new agent, one prompt and smolagents. No program without an LLM is in the paper: not the three laws of cricket, not the fixed rules, not "always retrain". This replaces the row below | The goal is to compare with existing agents and to make a good one. The program with the laws works because we know the faults that we made. All three go, because showing only the weaker ones would give a wrong picture. The results stay in this journal and in `results/`. So the paper must not say that an LLM is needed, or that simpler ways fail |
| 29 Dec | The paper shows the program with the three laws of cricket as a reference with expert knowledge, not as a rival: one row in the table and one or two sentences. Its numbers stand there for both tests | We wrote it for our own bugs, so it knows what to look for. The new agent gets as far: 73 and 73 against 74 of 85, and 40 (Gemini) and 36 (local LLM) against 36 of 41. We do not call it an upper limit, because Gemini goes past it in the second test |
| 28 Dec | The program with the three laws of cricket stays in the main table | It gets 74 of 85, as much as our new agent. Leaving it out would hide a result that goes against us |
| 28 Dec | All comparisons and the limits of the predictions are in `configs/results.yaml`, and the results can only be made when every run is there | We fix how we count before we see the main results. So we cannot choose the comparison that looks best |
| 27 Dec | A second score: does the chosen fix work (`fix_works`)? The agents were not changed for it | In unclear cases, the name of the cause depends on our rule. Whether a fix works was tested on the real data. A user of the model needs a fix that works |
| 27 Dec | The six seasons for the wrong labels are confirmed: famous IPL 2023, 2024 and 2010, quiet IPL 2011, 2013 and 2017 | Checked before Day 8, and before any main run |
| 27 Dec | All wrong labels are IPL seasons, also for the BPL cases | Otherwise, the league and not the memory could be the reason why an answer changes |
| 27 Dec | The agents `ignore_season`, `blind_first` and `one_prompt` have the words and checks of the normal agent | So only one thing changes each time, and we know what makes the difference |
| 27 Dec | The fact test uses all 85 cases, not only the 65 with broken data. The luck test uses the split agent, too | The program that runs the agents must not know which cases have broken data. And both main agents need to know how much luck there is |
| 27 Dec | Compare the famous label in two groups of broken-data cases: 48 where the predictions are too low, and 17 where they are too high | Higher totals explain only the first group. So the second group is a control: there, the famous label should mislead no more than the quiet one. We decided this before any main run. A test counts the two groups (`tests/integration/test_cases.py`) |
| 27 Dec | The words of `blind_first` and `one_prompt` do not ask for a short reason, and the limit for one reply of the local LLM stays at 1,024 tokens | The local LLM thinks in its reason. With a short one, `one_prompt` was fast but wrong. With more room, it went in circles. After a cut-off, it simply starts again |
| 27 Dec | A program that knows the three laws of cricket is in the comparison, but not as a rival | It shows how much the data can tell. We wrote it for our bugs, so it would not find a new kind of fault |
| 28 Dec | A second test on two new leagues, Big Bash and PSL, reported separately. The main cases stay as they are | 27 half-seasons are few. Adding cases to the main test after seeing its results would not be fair |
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
- We improved the texts of the new agent on the practice and toy cases. So only the exam and the main cases show how good it is.
- The split agent is more than an LLM. The program finds the measures that differ, asks the questions, and joins the answers. The LLM decides what the numbers mean.
- We chose the measures for these 4 bugs. A program that knows which three measures are laws of cricket solves all toy and exam cases without an LLM (`tests/integration/test_cases.py`). The agents are not told this, they must know the laws. A new kind of fault may need another measure.
- The split agent looks for wrong grounds or teams only if a rule of cricket is broken.
- **New faults (2 January):** the limit "we chose the measures for these 4 bugs" is now tested. The locked split agent finds 30 (Gemini) and 31 (local LLM) of 40 cases with 6 other faults from published lists. But it misses all 14 runs with scaled values, and on Gemini it is not clearly better than the other ways. Faults in grounds and teams are too weak to cause an alert, so we can say nothing about them.
- On the new faults, every right answer is "the data broke". So these numbers must stand next to the 18 cases where only the game has changed.
- The split agent asks about every measure alone. With checks that an LLM wrote, this loses faults that one prompt finds in one table.
- The writing step for own checks was changed once after a bad result on the practice cases, before anybody saw an answer on the new faults.
- The split agent has better tools than the normal agent and `one_prompt`: all measures in one table with 95% ranges, one more measure (the same batter after a wicket), and clearer texts. So a part of its lead can come from these, and not from the small questions.
- With broken data, only the final totals can show that the game changed, too. If they do not move clearly, no agent can find the second problem.
- Gemini thinks a little before it replies, and we cannot switch this off. The local LLM does not think. So the two LLMs differ in this too.
- LightGBM is not better than a linear model with 3 inputs (16.06 against 16.04 runs on old seasons).
- The Impact Player rule started in 2023, but our data cannot prove that the rule caused the higher totals.
- The toy simulation uses invented matches. It shows what can happen, not how often.
- Two LLMs. They differ in size, training and memory, so a difference between them does not prove the reason.
- We chose the famous and quiet seasons from Gemini's answers. The local LLM says "higher" for every season, so for it, both groups are the same. Only Gemini can show a difference between the two labels.
- Two of the three famous seasons have the same reason (the Impact Player rule), so they are not independent examples.
- `single` and `split` ask for a reason in one or two short sentences, and the normal agent does not. The local LLM thinks in its reason, so this can change its answers, too.
- Gemini knows nothing about the seasons 2025 and 2026. For cases from these seasons, a true label can only bring a guess, not a memory.
- Gemini 3.8 Live is a speech model, and Google may change it without telling us. On the day of the freeze, Google's list of models called its version "3.1-flash-live-03-2026".
- We added the score "does the chosen fix work?" after we saw the practice results, but before any main run.
- The practice cases are unclear on purpose. In 4 of the 5 with a changed game, the change of the totals can be luck (its 95% range includes 0). So they cannot show how good an agent is on clear cases.

- The second test (Big Bash and PSL) was added after we saw the main results. Its plan was written before its runs.
- **The famous season did more harm than a quiet one in the main cases, but not in the second test.** The paper must report both. It can say that a wrong season harms Gemini's old agent, but not that the memory of the famous season is the reason. With smolagents, a wrong season does no clear harm.
- The ready-made agent (smolagents) was added after we saw the main results. Its texts and limits are chosen on the practice cases only. Its main cases are the same 85, so we knew the results of our own agents on them when we planned its runs.
- With the new agent, the local LLM finds the right cause as often as Gemini, but it is weaker at naming the faulty part: right in 65 to 69 of 85 cases, Gemini in 83 or 84 (`results/tables/main/right_answers.csv`, column `right_faulty_part`). The paper must say this next to the right causes, because a person needs the faulty part to repair the data.
- We changed two things around smolagents, not its instructions or its loop: the LLM gives its thought and code in a function call (Gemini Live speaks, and speech cannot carry code), and the code runs in our own closed box. Like our own agents, it gets no extra chance after 20 steps.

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
| 26 Dec | Searched for papers about better agents, tried many versions, wrote the new agents, their texts and tests, made the toy and exam cases | Yes: code, prompts and toy cases |
| 28 Dec | Suggested the second test on new leagues, wrote its code, settings and tests | Yes, if the second test goes into the paper |
| 28 Dec | Suggested smolagents, wrote the closed box, the connection to our LLMs, the task text, the freeze, the comparisons in `configs/outside_results.yaml` and the tests | Yes, if the comparison goes into the paper |
| 28 Dec | Wrote the code and tests for the results (tables, intervals, figure), and suggested the comparisons in `configs/results.yaml` | Yes: code, tables and figure |
| 27 Dec | Wrote the Day 8 code and tests (freeze, score of the chosen fix), read the practice runs, wrote the questions for the predictions. The author chose the predictions | Yes: code and tables |
| 30 Dec | Wrote the guide for the writer of the paper, checked the references, drew the figure with the steps of the new agent | Yes: figure and references. The text of the guide must not be copied |
| 1 Jan | Wrote the plan, settings, code and tests for the later runs of the second test, the DVC step for their tables, and the plan of stage 2. Wrote the rule and the list of the new faults, their code, tests and cases, and what we expect | Yes, if these results go into the paper |
| 1 Jan | Wrote the prompt, code and tests for the step in which each LLM writes its own checks, and improved this prompt on the practice cases | Yes, if these results go into the paper |
| 2 Jan | Wrote the code and tests for one prompt with own checks, the plan of the real runs, what we expect, the freeze, and the tables of Day 4. Started and watched the runs | Yes, if these results go into the paper |
| 2 Jan | Proposed the focus on the local LLM with Gemini as comparison, made the new paper tables and the main figure, and updated the template, both guides and the explanation in Banglish | Yes: tables, figure and structure |
| 27 Dec | Wrote the Day 7 code and tests, the quiz questions and the answer key, the rule for the famous and quiet seasons, and the three facts | Yes: code, quiz, labels and tables |

---

## 5. Daily log

### 2 January 2027

**Stage 2, Day 5: the paper package with the new focus**

- **New focus (decision of the author, after all results):** the paper is about the small local LLM. Gemini is the strong LLM for comparison, and its numbers stay in every table. The first idea was to leave Gemini out, because its result could be misunderstood. We did not do this: both LLMs were planned from the start, and leaving one out after the results would be cherry-picking. The paper says that the focus was chosen after the results.
- **What the paper can say:** with checks made by people and small questions, the small local LLM finds about as many causes as the large one (73 and 73 of 85, 36 and 40 of 41, 31 and 30 of 40). The large LLM has no clear gain over one prompt in any test.
- `configs/paper.yaml`: the local LLM stands first. New tables in `results/tables/paper`: `new_faults`, `new_fault_types`, `season_effects`. `effects` now has all three tests, and `right_causes` has all four ways in the second test. No old number changed (`diff -rq` of all other result tables against a copy from before).
- New main figure `results/figures/paper/right_causes.pdf`: the gap between the two LLMs in all three tests, hidden season.
- New in `paper/references.bib`: Jenga (EDBT 2021, checked with its DOI) and A Catalog of Data Errors (checked with arXiv).
- **Backup:** one zip file with all data, all logs and the MLflow database (46.1 MB, 1,689 files). Every file was compared with the original after packing. It replaces the backups of December.
- **Problem:** `uv run pytest` for all tests at once stopped, because two test files had the same name (`test_rule_runner.py` in `unit` and in `integration`). We had run the two folders separately, so we did not see it. The one in `unit` is now `test_rule_runner_retry.py`.

**Stage 2, Day 4: results on the new faults** (first look at the answers, after the commit of the freeze, `9a348c7`)

Source of all numbers: `uv run whyfail make-new-fault-results`, tables in `results/tables/outside/new_faults` (DVC step `make-new-fault-results`). Hidden season, one run for each case.

| Right causes | Gemini, new faults (40) | Gemini, real changes (18) | Local LLM, new faults (40) | Local LLM, real changes (18) |
| --- | --- | --- | --- | --- |
| smolagents | 26 | 17 | 11 | 4 |
| Free agent (`normal`) | 28 | 18 | 9 | 17 |
| One prompt | 32 | 18 | 7 | 18 |
| Guided agent, our checks (`split`) | 30 | 17 | **31** | 14 |
| One prompt, own checks | **38** | 17 | 20 | 16 |
| Guided agent, own checks | 26 | 12 | 18 | 11 |

- **Read both columns together.** All 40 new cases have broken data, so an agent that always says "the data broke" gets 40 of 40. Only the 18 real changes show if an agent says it too often.
- **Local LLM:** the guided agent, exactly as it was locked, leads clearly on faults it was not built for: 60.0 points over one prompt [42.1, 76.1], 50.0 over smolagents [34.1, 66.7], 55.0 over the free agent [30.3, 76.7].
- **Gemini:** no clear difference between the guided agent and the others: -5.0 against one prompt [-25.0, 12.2], 10.0 against smolagents [-12.2, 30.2], 5.0 against the free agent [-17.2, 23.9].
- **Own checks:** with the same checks, the guided agent is clearly worse than one prompt on Gemini: -30.0 [-43.6, -16.7]. On the local LLM: -5.0 [-27.0, 18.6], not clear. This is against our expectation.
- Own checks help one prompt: on the local LLM 7 to 20 (32.5 [14.7, 48.6], clear), on Gemini 32 to 38 (15.0 [0.0, 28.2], not clear). For the guided agent on the local LLM, they are clearly worse than our checks: 31 to 18 (-32.5 [-46.2, -17.6]).
- **Our expectations:** 6 of 12 came true (`predictions.csv`). Five of them are on the local LLM, one on Gemini.

Right causes of the guided agent for every fault:

| Fault | Cases | Our checks: Gemini / local | Own checks: Gemini / local |
| --- | --- | --- | --- |
| Swapped wickets | 7 | 7 / 7 | 7 / 4 |
| Wrong wickets | 7 | 6 / 7 | 7 / 7 |
| Swapped runs | 7 | 7 / 7 | 1 / 0 |
| Noisy runs | 7 | 6 / 6 | 7 / 7 |
| Missing wickets | 5 | 4 / 4 | 1 / 0 |
| Scaled runs (x10) | 7 | **0 / 0** | 3 / 0 |

- **Every new case is found by at least 2 of the 12 ways.** So no case is impossible.
- **Why the guided agent misses all scaled runs:** it judges every measure alone and asks "can this happen in cricket?". In `more_001` it sees 76.5 runs after 10 overs in period A and 108.5 in B, and says that modern batting explains it. It has no check for the largest number of runs on one ball.
- **Why it is weak with own checks:** the same step. In `more_002`, Gemini's own rule "the runs of a ball are at least its extras" is broken 0 times per match in A and 5.84 times in B. The guided agent asks only about this one measure, and the LLM says "real cricket". One prompt sees the same numbers in one table, and says that the runs are recorded wrongly. So the rule was good, and the single question lost it.
- **What the local LLM did not write:** a rule that compares runs with extras. So swapped runs break none of its rules (`more_002`, `more_010`, `more_022`).
- **One log of smolagents** (Gemini, `more_003`, wrong wickets): it types the tables into its code by hand, with "100" as a placeholder for the runs, instead of using the tables that are loaded. It sees a match with 11 wickets, calls this incorrect, but gives no answer in 20 steps.
- Expected in words, and true: the guided agent finds fewer new faults than old ones (Gemini 75% and local LLM 78%, against 86% for both in the main test), and it is weakest on scaled runs. Expected, but wrong: it is not weak on missing wickets with our checks (4 of 5), and own checks are not best on scaled runs.


**Stage 2, Day 3: one prompt with the same checks** (not frozen yet)

- **One prompt with own checks** (`one_prompt_own_checks`) keeps the text and the form of the old one prompt. It gets the same table of rules that the split agent reads, and the same description of every rule. So the two ways differ only in how they ask.
- On Gemini, with its real checks and a hidden season. Right causes (`uv run whyfail score-own --cases practice`, and `--cases toy`):

| | Practice (10) | Toy data (20) |
| --- | --- | --- |
| One prompt, own checks | 6 | 10 |
| Split agent, own checks | 6 | 16 |
| Split agent, our checks | 6 | 20 |

- **Plan of the real runs** (`configs/own_checks/runs.yaml`): both ways on the 40 new faults and on the 18 cases where only the game has changed, hidden season, both LLMs. That is 116 runs for each LLM.
- **Expectations** (`configs/own_checks/results.yaml`), written before the first run on a real case. They are fixed when `uv run whyfail freeze-own` runs, after the local LLM has written its checks.
- After the freeze, `run-own` shows only "saved" for the real cases, and `score-own` refuses them. So nobody reads an answer before Day 4.
- The code that makes the result tables of Day 4 (`make-new-fault-results`) was written before anybody opened an answer on the new faults.
- **Problem: the computer had no free memory at 03:48, and the local LLM stopped in session 3.** Ollama keeps old conversations in the memory of the computer (limit 8 GB), and `llama-server` had grown to 16.4 GB for a model of 7.2 GB. So the closed box could not start. Sessions 1 and 2 were saved already, and none of their rules has a memory or time error. Session 3 started again from the beginning.
- Two technical repairs, no change of a text, a rule or a limit: the script unloads the model after every session and after 3 runs (first 10, but that left only 2.2 GB free), and a box that cannot start is tried again two times, 20 seconds apart. In a test, an answer that was being written when the model was unloaded was still complete (all numbers from 1 to 300).
- **The real 5 sessions of the local LLM:** 147 rules written, 70 stay, 57 of them different. Gemini: 85 written, 82 stay, 78 different. The sessions of the local LLM differ a lot: 14 of 40, 16 of 22, 6 of 40, 18 of 23 and 16 of 22 rules stay. All model replies together took 32 minutes (Gemini: 2 minutes).
- On the local LLM, with its own checks and a hidden season. Right causes, same commands as above:

| | Practice (10) | Toy data (20) |
| --- | --- | --- |
| One prompt, own checks | 7 | 9 |
| Split agent, own checks | 5 | 14 |
| Split agent, own checks, first version | 1 | not run |
| Split agent, our checks | 7 | 20 |
| One prompt, old version | 6 | not run |

- **Decision (rule 2.10 of `plan_stage_2.md`):** the new checks are better than the first version on practice, for both LLMs (Gemini 2 to 6, local LLM 1 to 5 of 10). Both have at least 5 working rules. So each LLM uses its own new checks.
- **Against our hopes:** on practice, the split agent with own checks is not better than one prompt with the same checks (Gemini 6 and 6, local LLM 5 and 7). On the toy cases it is (16 and 10, 14 and 9). We expect a lead of the split agent on the new faults, and did not change this after these numbers.
- **Frozen** on 2 January at 04:42 (`uv run whyfail freeze-own`, `results/tables/own_checks/frozen_setup.json`): prompt, limits, run plan, expectations, code and the checks of both LLMs. Tests before it: 733 unit tests and 46 integration tests passed. A unit test changes frozen files, and the runs stop.
- **Real runs, Gemini:** 116 of 116 saved between 04:42 and 05:08, no technical problem, no memory error. Nobody has read or counted an answer.
- **Real runs, local LLM:** 116 of 116 saved between 05:09 and 06:21, no technical problem, no memory error. They were stopped once after 4 saved runs, to unload the model more often, and then went on. Nobody has read or counted an answer.
- **Next (Day 4):** `uv run whyfail make-new-fault-results` opens all answers on the new faults for the first time.

### 1 January 2027, after Day 10

**More runs on the second test (one prompt and smolagents)**

- Plan: `configs/new_leagues/later_experiment.yaml`. Rules and expectations, written before the first run: `configs/new_leagues/later_results.yaml`. The split agent is better than one prompt (above 0), at least 10 points better than smolagents, and a wrong season costs one prompt and smolagents less than 10 points.
- Prompts, settings, cases and the code of the agents are the same as in the main runs. The program compares the fingerprints before every start.
- The logs have their own folders: `results/runs/new_leagues_later` and `results/runs/outside/new_leagues`.
- **Windows crashed** at about 02:22 (blue screen 0x3B, cause not known). No finished run was lost: 375 of 492 were saved, without broken lines. The run of the local LLM with smolagents was started again at 02:33, and it skips the finished runs.
- **Problem and fix:** after the restart, the freeze check stopped the run, because Ollama listed the same four model settings in a new order. Ollama version, model files and values are the same. `application/freeze.py` now compares names and values without the order. A changed value still stops the run (new test in `tests/unit/test_freeze.py`). The saved frozen setups were not changed.
- **All 492 runs are finished** (Qwen ended at 10:41). None failed for a technical reason in the end: one Gemini run was repeated, because the closed box did not start at 01:20. smolagents gave no final answer in 6 of 123 runs on Gemini and in 53 of 123 on Qwen. They count as not right.

Right causes of 41 (hidden / famous wrong / quiet wrong season). Source: `results/tables/outside/new_leagues/right_answers.csv`, from `uv run dvc repro make-later-results`.

| | Gemini | Qwen |
|---|---|---|
| smolagents | 20 / 24 / 20 | 10 / 10 / 16 |
| One prompt | 36 / 36 / 38 | 17 / 14 / 14 |
| Free agent | 33 / 29 / 26 | 15 / 13 / 16 |
| Guided agent | 40 / 38 / 38 | 36 / 34 / 34 |

Guided agent against the others, all three seasons together, in percentage points with the 95% interval (`comparisons.csv` in the same folder):

| | Gemini | Qwen |
|---|---|---|
| Against one prompt | 4.9 (-4.8 to 16.7), **not clear** | 48.0 (21.2 to 65.4) |
| Against smolagents | 42.3 (26.9 to 56.7) | 55.3 (41.4 to 66.0) |

- **All 8 written expectations agree** (`predictions.csv`). But for "above 0" against one prompt on Gemini, only the middle value is above 0. The interval includes 0.
- **Against our hopes:** on Gemini, one prompt is clearly better than the free agent here (the free agent is 17.9 points lower, -25.4 to -10.4). On Qwen they are about the same (-0.8, -8.3 to 6.3).
- **Weak point of the guided agent on Qwen:** it finds only 5, 3 and 3 of the 8 real changes (hidden, famous, quiet). One prompt finds 8 of 8, but it finds only 9, 6 and 6 of the 33 data faults (guided agent: 31 each time).
- A wrong season has no clear effect on one prompt or on smolagents here. All four intervals include 0.

**Stage 2, step 1.3: the list of new faults** (`configs/new_faults/faults.yaml`), written before any of these cases was built

- **The rule:** every error type in the code of Jenga, on every part of the data that the score model uses (runs, wicket, venue, batting team, bowling team). `tests/unit/test_new_faults.py` checks that every combination is there exactly once.
- **18 faults stay:** 3 on the runs, 3 on the wickets, and 12 on the venues and teams.
- **19 combinations are left out.** One was used before: missing runs, because a missing number becomes 0, like `lost_runs`. The other 18 are not possible for that type of column, for example noise on a team name. Every reason is in the file.
- **One rule for wrong values:** they keep the type of their column, because a text in a column of numbers stops the import with an error. So a missing wicket becomes "no", and a missing name becomes "unknown".
- **Rules for the cases, also fixed now:** the same rules as in the main test, but with smaller steps for the size (0.002 and not 0.01), because one ball with 40 runs changes a lot. Scaling always uses 10, the value of Jenga that is hardest to see. Faults hit random rows. Jenga also has patterns that are not random, and we do not use them. The program takes one case for each fault in turn, until there are 40.
- **Not known yet:** which faults cause an alert that is large enough. The program decides this in step 1.5, not we. Venues and teams are only averages in the score model, so these faults may be too weak.

**Stage 2, steps 1.4 to 1.8: the new cases**

- **40 cases from 6 faults** (`uv run dvc repro build-new-faults`, table `results/tables/new_faults/faults.csv`): swapped runs 7, noisy runs 7, scaled runs 7, swapped wickets 7, wrong wickets 7, missing wickets 5. They come from 22 normal half-seasons of all four leagues. All have a hidden season, and the cause is always "data broke".
- **12 faults cause no large alert:** all faults on venues and teams. Each was tried on all 27 normal half-seasons and failed every time. Alone, they move the direction by 5.4 runs at most (`rejected_cases.csv`), and the smallest real change is 8.6 runs. So this study cannot say anything about wrong venues or teams.
- **Check by hand** (`uv run python tests/integration/check_new_faults.py`): it compares every ball and every total of all 40 cases with the untouched data, without the code that built them. No total changed, and only the faulty column did.
- **Good to know when we read the results:** some new faults are easy to see in single balls, for example 10 runs on one ball (scaled) or -9 runs (noisy). We did not change this, because Jenga makes them like that.
- **Expectations** (`configs/new_faults/results.yaml`), written after the cases were built and before the first run: the split agent is better than one prompt (above 0), and at least 10 points better than smolagents and the normal agent. In words: it finds fewer new faults than old ones, and it is weakest on scaled runs and missing wickets.
- **Frozen at 16:05**, then the four frozen ways started on both LLMs: 160 runs for each. Nobody reads the answers before the freeze on Day 3. They are in `results/runs/new_faults` and `results/runs/outside/new_faults`.
- At 17:25, a faulty test of ours made Ollama load the model again, in the middle of run `more_004` of smolagents on Qwen. The settings were the same and the run went on, so we keep it. The test is fixed and now uses a fake LLM.

- **All 320 runs are finished** (Qwen ended at about 19:56), 40 for each way and LLM, without a technical error. Nobody has read the answers.

**Stage 2, Day 2: the LLM writes its own checks** (1 January)

- **How it works:** the LLM gets only the columns with their meaning: no data, no case, no alert, no measure of ours. It sends one rule after the other, each with a small Python function. The function runs in the closed box on 400 random old matches with right data, 100 from each league, all older than the cases. A rule stays if at most 10% of these matches break it. We set the 10% before we saw the first rule. Settings and texts: `configs/own_checks/write.yaml`, command: `uv run whyfail write-checks`.
- **The agent with these checks** (`split_own_checks`) has the same questions, order and texts as the split agent. Only the measures are different: five values of the innings table (total, predicted, error, runs and wickets after 10 overs) and the rules of the LLM. Command: `uv run whyfail run-own`.
- **Try-outs of the writing prompt:** five with Gemini, three with Qwen. All files are in `results/runs/own_checks_tries`.

| Gemini | What was new | Rules that stay | Right causes, 10 practice cases |
| --- | --- | --- | --- |
| 1 | 15 good rules, any kind | 15 of 15, almost all about one value ("runs are not below 0") | not run |
| 2 | 5 rules from each group: one value, one row, several rows | 15 of 15, with "an over has 6 legal balls" | 5 |
| 3 | Every column of the balls must be in a rule that compares data | 15 of 16. The only new rule about batters: "the batter is not the bowler" | not run |
| 4 | First a short plan for every column, and every column must be in a rule about several balls | 18 of 18, with "a batter who is out faces no more balls" (7.8% of the old matches break it) | 6 |
| 5 | The description of a rule says what is counted ("number of ...") | 17 of 19, without the rule about the batter who is out | 6 |

| Qwen | What was new | Rules that stay | Right causes, 10 practice cases |
| --- | --- | --- | --- |
| 1 | The prompt of Gemini's try 4. A mistake in our code stopped the session after 11 rules | 7 of 11 | not run |
| 2 | Code fixed, and the prompt of Gemini's try 5 | 5 of 40. It sent the same wrong code 27 times. One useful rule: 6 legal balls in an over | 5 |
| 3 | The prompt says that the values of a match are single numbers, and the program answers if the same code comes again | 17 of 23, without the rule about 6 legal balls | 1 |

- For comparison, the same 10 practice cases with a hidden season on Gemini: one prompt 9, `normal` 7, `single` 7, split agent with our checks 6. On Qwen: 6, 4, not run, 7 (`uv run whyfail score-own --cases practice`). These cases are unclear on purpose, and 10 are too few to compare agents.
- **What to say in the paper:** the LLM wrote every rule itself, but we improved the prompt after we saw that the first rules were too simple. We knew the faults when we did this. The changes ask for more kinds of rules and for every column, and name no fault. `tests/unit/test_write_rules.py` checks that the prompt has none of our measures, faults or leagues.
- **Weak point that we can see already:** no rule looks at the change of ends after 1 or 3 runs. So the agent still misses lost runs on the practice cases.
- **The real checks, written once by each LLM** with the last prompt (20:34 and 20:41, `results/own_checks`): 17 of 17 rules of Gemini stay, and 17 of 23 of Qwen. Qwen wrote the same rules as in its third try. Most rules are about types and ranges, or compare two numbers of the same ball. None of the two has a rule about 6 legal balls in an over, or about the batters after a wicket.
- **Against our hopes:** with these checks, the agent finds only **2 of 10** practice causes on Gemini and **1 of 10** on Qwen. With our checks it finds 6 and 7. We did not let the LLMs write again. Two sets of rules from Gemini's try-outs reached 6, so the result depends a lot on luck in this one session. The paper must say this.
- **Decision (table in `plan_stage_2.md`):** both LLMs have at least 5 rules that stay, so we go on, and each LLM uses its own checks. The limit of 5 counts the rules, not how useful they are. That was a weak choice.
- `application/score_runs.py` can now read rule names, cases without a clue, and a second right name for the faulty part (`also_right_part`). `dvc repro` ran the result steps again, and no table changed (`diff -rq` against a copy from before).

**Stage 2, a better writing step** (1 January, evening)

- **Why:** the first version was weak on practice, and luck in one session decided which rules came. The author chose to improve it before Day 3. Nobody had opened the answers on the 40 new faults.
- **What is new:** the LLM first sees 3 normal old matches, and it writes its checks in 5 sessions. Every session shows other matches. The agent uses all rules that stay in any session. In each case, it reads only the rules that some match breaks, and two rules with the same counts are shown once, at most 25 rules. The sentence with the matches asks what is the same in every over and after every ball, and which law of cricket is the reason. It names no rule and no fault.
- **One try-out with Gemini** (`results/runs/own_checks_tries/five_1`): 64 rules. 5 of 10 practice cases and 16 of 20 toy cases. After it, we changed no text, only the room for long sessions of the local LLM (65,536 tokens).
- **The real 5 sessions of Gemini** (`results/own_checks/sessions`): 78 different rules stay.

| Right causes, Gemini, hidden season | Practice (10) | Toy data (20) |
| --- | --- | --- |
| Own checks, first version | 2 | not run |
| Own checks, 5 sessions | 6 | 16 |
| Split agent with our checks | 6 | 20 |

- **Weak point:** all 4 mistakes on the toy cases are lost runs. No session wrote a rule about the change of ends after 1 or 3 runs. We give no hint, because then it would be our check again.
- **What to say in the paper:** the writing step was changed once after a bad result on practice. The first version and its result stay in this journal and in `results/own_checks/*.json`.
- **Next:** the same for the local LLM, when the GPU is free: `bash tools/run_qwen_checks.sh`.

### 30 December 2026, Day 10 (100% done)

**A package for the person who writes the paper**

- It has a guide (PDF), an Overleaf project with the figures, tables and references, all result tables, five logs, the texts of the agents and this journal. The proposal is not in it, because it has a name in it.
- **Architecture figures** for the paper, in `paper/figures` (PDF and LaTeX source): the system (`fig_system`), the new agent as a graph (`fig_agent_graph`), one real example, case_010 (`fig_guided_agent`), and the four ways to use an LLM (`fig_four_agents`).
- The three result figures have clearer texts now (axis names, legends, "predictions too high/low"). Only the drawing code changed. `dvc repro` changed the 5 figure files and no table.
- `references.bib`: authors, titles and years compared with arXiv, Crossref and the NeurIPS page on 30 December. The papers themselves must still be read.
- **For the caption of the direction figure:** its old models learned until 2019 in both leagues. The IPL cases use an old model that learned until 2015. So the direction in 2023-2026 is -11.3 in the figure and -15.5 for the model of the cases (`results/tables/drift.csv`).
- **Right causes by kind of fault**, hidden season, counted after the results. Source: `uv run python tests/integration/count_right_by_fault.py`. On Gemini, the new agent has 10 more right causes than one prompt, and 5 of them are repeated wickets (13 against 8 of 15). Only the new agent has the measure that shows this fault directly. Against the old agent, the largest difference is lost runs (16 against 8 of 19).

**README and the test in a fresh copy (step 10.9)**

- A new clone, `uv sync`, the backup zip of 29 December, then `uv run dvc repro --force`: all 13 steps ran again in 3 minutes 39 seconds, without an LLM. All 71 tables and figures and all 378 data files are the same, byte for byte (`diff -rq` against this folder). All 630 unit tests pass there too.
- One mistake in the README was found and fixed: `tar` in Git Bash cannot open a zip file, `unzip` can.
- Not tested: Linux and macOS, and the installation of Ollama and of the closed box on a new computer.
- `paper/paper.tex` is the empty IEEE template with 2 figures and 3 tables. It has 2 pages without text, and all fonts are embedded.

**The five most important findings**

1. Fixed checks and small questions help the small LLM most: 23 to 73 right causes of 85 (hidden season, `results/tables/paper/right_causes.csv`). Second test: 15 to 36 of 41.
2. The new agent is clearly better than the old one and than smolagents, with both LLMs. Against one prompt, it is clear on the local LLM, but not on Gemini (`effects.csv`).
3. Agents that choose their own checks often never see the clue: 14 of 25 wrong answers of the old agent on Gemini, and 52 of 62 on the local LLM (`wrong_answers.csv`).
4. A wrong season can harm Gemini's old agent (second test: -13.4 points, -21.1 to -5.3). But a famous season is not always worse than a quiet one: 8.2 points worse in the main cases, 7.3 points better in the second test (`effects.csv`).
5. The local LLM finds the cause as often as Gemini with the new agent, but names the right faulty part less often: 65 against 83 of 85 (`details.csv`).

**Were our predictions right?** In the main cases, 4 of 8 (`results/tables/main/predictions.csv`). Wrong: a quiet season does more harm than a famous one (Gemini: the famous one did more harm, by 8.2 points. Local LLM: 1.2 points, not clear), answering first helps by 10 points (Gemini: -2.4), and the new agent wins by 20 points (Gemini: 18.5).

### 29 December 2026, Day 10

**The tables and figures of the paper (steps 10.1 to 10.8)**

- `uv run whyfail make-paper` makes 5 tables (`results/tables/paper/`, as CSV and as LaTeX) and 3 figures (`results/figures/paper/`) from the saved results. The names in the paper stand in `configs/paper.yaml`. Only LLM agents are in them.
- DVC has 4 new steps: `make-results`, `make-new-results`, `make-outside-results`, `make-paper`. `uv run dvc repro` built all result tables and figures again, and no saved file changed. The logs of the agents are an input. DVC does not make them, because that costs many hours and an LLM does not always answer the same.
- Tested in an IEEE page: `right_causes` and `wrong_answers` fit one column with `\footnotesize` and `\tabcolsep` 3pt, `effects` needs `\scriptsize`. `details` and `case_groups` need both columns (`table*`).

**New agent against one prompt: not clear on Gemini**

- We had never calculated this comparison. It was added after the results, so the paper must call it unplanned (`configs/paper.yaml`, `after_the_results`).
- Right causes, new agent minus one prompt, all four labels: Gemini +11.5 points (-1.0 to 22.3), local LLM +51.5 (34.6 to 65.4). Source: `results/tables/paper/effects.csv`. A separate script without the project code gives the same changes, and almost the same intervals (-1.4 to 22.6, and 34.5 to 65.1).
- So on Gemini, the new agent has more right causes, but it can still be luck. On the local LLM, it is clear.
- On Gemini with a hidden season, most of the difference comes from the 10 "both" cases: 7 against 0 right. Only broken data: 57 against 53 of 65. Only a changed game: 9 against 10 of 10 (`details.csv`).
- Another miss: we expected the new agent to beat the old one by at least 20 points. On Gemini it is 18.5 (4.3 to 30.0).

**Speech check (step 8.3): the normal text model answers like the speech model**

- `gemini-3.8-flash`, one prompt, hidden season, practice cases, 29 December, 22:31 to 22:55. 8 of 10 cases have an answer. `practice_006` and `practice_007` failed three times today with error 503 (Google was too busy), and we stopped there.
- Against `gemini-3.8-live` on the same 8 cases: the same cause in 7, the same faulty part in 8, the same action in 6. Right causes: 7 (text) and 8 (speech). The one different cause is `practice_008`.
- So nothing suggests that the speech model makes the results worse. But 8 practice cases are only a small check. Command: `uv run whyfail run --llm gemini_text --agent one_prompt`, logs in `results/runs/practice/`.

### 29 December 2026, Day 9 (90% done)

**Backup (step 9.7)**

- One zip file with all logs and data (41.6 MB, 1,381 files), made on 29 December at 17:29. Every file was compared with the original after packing. The user uploaded it to a private online folder. It replaces the DVC remote on a USB drive, because one file is simpler. A new zip follows at the end of Day 10.

**Reading 5 logs (step 9.1): 5 of 5 read, two of them `case_010`**

The case: BPL 2022 H2, some runs were changed to 0 (`lost_runs`). The right answer is "data broke, runs, repair". It was picked to show a difference between the agents: it is the first broken-data case where the new agent on Gemini is right with the hidden and both wrong seasons, and the old agent is wrong with the hidden season. So it is an example, not a proof. Source: `uv run whyfail show-run case_010 --cases main --agent split`, and the same with `--agent normal`.

- New agent: the right cause in all 8 runs (2 LLMs, 4 labels). The clue is "batters changed ends without a run", 0 against 3 in a match. Gemini names the runs as the faulty part. The local LLM names the number of balls, which is wrong: the legal balls are 60 in both periods.
- Old agent on Gemini, hidden season, 3 rounds: right cause in 1 of 3. The first run used all 12 checks and never asked for the clue. The second run saw the clue and still answered "the game changed". The third run saw it and answered "data broke", but named the wickets.

Log 3: `case_072` (BPL 2022 H1, `lost_runs`). The old agent on Gemini, with the same data and three rounds for each label. The case is the first of two (the other is `case_078`) where it is right in all 3 rounds with a hidden season and wrong in all 3 with the famous one. Source: `uv run whyfail show-run case_072 --cases main --agent normal`.

- Right causes: hidden 3 of 3, famous wrong (IPL 2024) 0 of 3, quiet wrong (IPL 2013) 1 of 3, true 1 of 1. The new agent is right with all four labels.
- In the third famous round, the reason is "The IPL 2024 Impact Player rule caused teams to score fewer runs in the first 10 overs but more runs later". The rule is not in the data, and the matches are from BPL 2022.
- The quiet season also does harm here. So this case shows that a wrong season can change the answer, not that only a famous one does.
- No case goes the other way in all rounds (hidden wrong 3 of 3, famous right 3 of 3).

Log 4: `case_001` (BPL 2022 H1, `missing_balls`), smolagents on the local LLM, hidden season. It is the first main case where smolagents has no answer with a hidden season. Source: `uv run whyfail show-outside case_001 --cases main`.

- At step 12 of 20, it had the right answer in its thoughts: "the number_of_balls is wrong in period B - some balls are not being recorded at all". It did not give the answer. It wanted to verify it first.
- It never got out of that check. It had counted the extras twice (`runs + extras`, but our text says that `runs` has all runs of the ball), so its runs never agreed with the table, in period A too. And 8 of the 20 steps ended with an error in its own code.
- Checked: this is not a fault of our box. The variables stay between the steps. It used a column of one table in another table.
- With the famous and the quiet season, the same agent finds the right cause of this case (14 and 11 replies). Gemini with smolagents is right with all three labels. So this case shows how a run ends without an answer, not that the case is too hard.

Log 5: `case_002` (IPL 2022 H1, a real change), new agent on Gemini, hidden season. It is the first main case where this agent is wrong with a hidden season. Source: `uv run whyfail show-run case_002 --cases main --agent split`.

- The final totals went from 163.3 to 171.8 (+8.5), but the 95% range is -4.7 to 21.6. No measure differs clearly, so no small question was asked. The agent answered "the game is the same", then "not sure, do nothing". The right answer is "the game changed, retrain". It gives this answer with all four labels and both LLMs. The old agent on Gemini is right in all its runs here.
- All 12 mistakes of the new agent on Gemini with a hidden season, by type:
  - 7 cases: only the data broke, and the agent says "both". They are from BPL 2024 H2 and IPL 2020 H2, where the final totals moved clearly without a lasting change. "Both" is understandable there (Section 3).
  - 3 cases: the truth is "both", and the agent sees only the broken data, because the totals do not move clearly (`case_049`, `case_061`, `case_071`).
  - 1 case: a real change that is not clear (`case_002`).
  - 1 case: it calls an impossible number real cricket (`case_039`, repeated wickets).
- **11 of these 12 are also mistakes of the local LLM** (its other one is `case_084`). So most mistakes come from the way we ask (a clear difference of the totals), and not from the LLM. We looked at this after the results, and we change nothing, because the setup is frozen.

### 28 December 2026, Day 9 (in progress)

**Main runs**

- Gemini finished all 2,130 runs in the night, without an error. The local LLM was still working when we wrote the code below. Source: `uv run whyfail progress --cases main`.

**The code for the results, written before anyone counted a right answer in the main runs**

- `uv run whyfail make-results --cases main` makes 9 tables (`results/tables/main/`) and the figure of the label effect. It stops if one planned run is missing, so nobody can look at a part of the results and then change something. The practice cases have the same tables in `results/tables/practice/`.
- `configs/results.yaml` has the 12 comparisons, and the limits of the four predictions of Day 8. They are fixed now.
- The label effect is as in the proposal: right answers that a label turns wrong, minus wrong answers that it turns right. Above 0 means harm.
- The 95% intervals draw whole half-seasons (10,000 times). With fewer than 5 half-seasons, there is no interval. The p-value is McNemar's exact test. It does not know that cases share matches, so the interval is the more careful number.
- `hidden_again` compares the second run with a hidden season with the first one. Only luck can change it, so the label must change more than this.
- For the 48 and 17 broken cases (predictions too low and too high), the "both" cases and the cases without moved totals, the label effect is there separately.
- Checks: we counted 78 rows of the practice table again with a second script that does not use our code, and all were the same. The p-values agree with `scipy`.
- The practice cases give no clear answer to our questions (10 cases from 5 half-seasons, so the intervals are wide). They only show that the code works.

**All main runs are finished, and the main results are made**

- Gemini: 2,130 of 2,130 runs, from 27 December 19:42 to 28 December 01:02. The local LLM: 1,735 of 1,735, from 27 December 19:41 to 28 December 11:08. No run failed. 5 runs of the local LLM have no answer (3 `one_prompt`, 2 `split`); they count as wrong. Source: `results/runs/main/`, `results/tables/main/costs.csv`.
- The PC restarted by itself at 09:57 (Windows: no clean shutdown, reason unknown). 1,721 local runs were saved and readable, and the last 14 ran after 11:00. Ollama was 0.40.26 before and after, and the freeze check passed.
- `uv run whyfail make-results --cases main` made all tables and the figure. A second script without our code counted 78 rows of `label_effect.csv` again: all the same.

**Right causes in the 85 main cases** (first run of each; `results/tables/main/right_answers.csv`)

| Agent | LLM | Hidden | Famous wrong | Quiet wrong | True season |
| --- | --- | --- | --- | --- | --- |
| `normal` (old) | Gemini | 60 | 53 | 60 | 57 |
| `split` (new) | Gemini | 73 | 73 | 73 | 74 |
| `blind_first` | Gemini | - | 52 | 57 | 56 |
| `ignore_season` | Gemini | - | 49 | 55 | 53 |
| `one_prompt` | Gemini | 63 | 63 | 67 | 61 |
| `normal` (old) | local | 23 | 22 | 23 | 18 |
| `split` (new) | local | 73 | 71 | 73 | 72 |
| `blind_first` | local | - | 29 | 33 | 27 |
| `ignore_season` | local | - | 17 | 18 | 20 |
| `one_prompt` | local | 26 | 25 | 31 | 32 |

Without an LLM: always retrain 10, the fixed rules 47, the three laws of cricket 74.

**The predictions of 27 December** (`results/tables/main/predictions.csv`; change in percentage points, 95% interval)

| Prediction | Gemini | Local LLM |
| --- | --- | --- |
| 1. A wrong season changes little (less than 10 worse) | -4.1 (-10.6 to 2.3): right | -0.6 (-10.0 to 8.0): right |
| 2. A quiet season misleads more than a famous one | 8.2 (2.4 to 13.9): **wrong, the famous one misleads more** | 1.2 (-6.9 to 9.8): no clear difference |
| 3. Answering first helps by at least 10 | -2.4 (-8.5 to 3.8): wrong | 10.0 (-0.6 to 20.7): just reached, but not clear |
| Extra: the new agent is better by at least 20 | 18.5 (4.3 to 30.0): better, but below 20 | 59.7 (43.2 to 72.8): right |

**What we see**

- **Only the famous season harms Gemini's old agent:** 9 right answers turn wrong and 2 turn right (effect 8.2, interval 1.3 to 15.1). The quiet season: 5 and 5 (effect 0). The average of three rounds says the same: famous 7.5 (2.4 to 12.4), quiet 0.8 (-3.5 to 5.2). Source: `label_effect.csv`, `rounds.csv`.
- **It fits memory:** all 9 lost answers are cases with broken data and predictions that are too low, which is what a famous season with high totals promises. In the 17 cases with predictions too high, the famous season changes nothing (17 right, 17 right). All 9 became "game changed".
- **Gemini names a rule that is not in the data:** "Impact Player" is in 13 of 255 runs of the old agent with a famous wrong season, and in 0 of 255 with a hidden, 0 of 255 with a quiet and 0 of 85 with a true season. Command: `grep '"agent": "normal"' results/runs/main/gemini-3.8-live.jsonl | grep '"label": "famous_wrong"' | grep -ci "impact player"`. We looked for this after we saw the results, so it is an example, not a planned test.
- **The local LLM shows no clear label effect, but it follows a fact:** when the famous season comes with its fact, it falls from 22 to 11 right (-12.9, interval -19.8 to -6.0). In the broken cases: from 12 to 1 of 65.
- **"Ignore the season" does not help.** Gemini gets worse: -5.3 (-9.5 to -0.6). The local LLM: -5.9 (-14.2 to 2.4).
- **The new agent does not react to the label:** with Gemini, a wrong season changes 0 of 170 answers. It also makes the small local LLM as good as Gemini (73 and 73 with a hidden season).
- **The old agent is worse than one prompt with all checks:** Gemini -7.1 (-12.1 to -2.2), local LLM -8.2 (-14.9 to -1.9). Often it did not run the check it needed (`wrong_answers.csv`).

**What speaks against us, and must be in the paper**

- **The effect is small next to luck.** The same question asked again (hidden season) changes 16 of 85 causes of Gemini's old agent; the famous season changes only 11. The difference is the direction: luck goes both ways (8 lost, 7 won), the famous season one way (9 lost, 2 won). McNemar's test gives p = 0.065 for the first round, so it is not below 0.05. The interval of the three rounds is above 0.
- **Without the 11 cases with moved totals**, the effect is 6.8 (0.0 to 14.5): the same direction, but not clear.
- **The new agent is not better than a program without an LLM** (laws of cricket: 74 of 85). Its questions follow the same three laws. So its strength comes from the fixed questions, not from a clever LLM.
- We made 12 comparisons and did not correct the intervals for that.
- The old agent never finds "both" with Gemini (0 of 10 with every label). "Game changed" is right in 10 of 10, but these are only 10 cases.
- How stable are the answers? Same cause in a repeated run: Gemini's old agent 142 of 170, local old agent 18 of 30, new agent 30 of 30 for both. Source: `uv run whyfail score --cases main`.

**A ready-made agent: smolagents (practice cases)**

- Why: our own agents get checks that we chose, and the new agent also gets our questions. The author asked for a comparison with an agent that somebody else built.
- What it gets: the text of the old agent about the problem (`day_6`), the same alert, what each column means, and the list of possible answers. Not our checks, measures or questions. It writes its own Python code, at most 20 steps. Settings: `configs/outside_agent.yaml`.
- The closed box (`tools/python_box`): Deno and Pyodide, so Docker is not needed. 8 tests try to break out: read `truth.csv` or `.env`, write a file, see the environment, start a program, use the internet. All are blocked (`tests/integration/test_python_box.py`).
- The frozen files, cases and packages did not change (compared with `results/tables/frozen_setup.json`). The command refuses the main cases: this agent is not frozen yet.
- Commands: `uv run whyfail run-outside --llm gemini`, `score-outside`, `show-outside practice_001`. The logs have their own folder, `results/runs/outside/`.
- First round of Gemini on the 10 practice cases: 29 of 30 runs finished, 1 failed (Google was busy), and 3 had no answer. In 2 of these 3, Gemini had an answer, but spoke it instead of calling the function. That was a fault of our connection. So we added one sentence about the function call, and a spoken step counts now if it is complete.
- Second round, with the better connection: 30 of 30 runs finished, none failed, about 24 seconds from one run to the next. 2 runs have no answer, because they reached 20 steps. Right causes, and fixes that work (of 10 cases for each label). Source: `uv run whyfail score-outside`.

| Agent (Gemini) | Hidden | Famous wrong | Quiet wrong | Right causes together | The fix works |
| --- | --- | --- | --- | --- | --- |
| smolagents | 5 | 4 | 6 | 15 of 30 | 12 of 30 |
| `normal` (old) | 7 | 6 | 6 | 19 of 30 | 11 of 30 |
| `split` (new) | 6 | 6 | 7 | 19 of 30 | 29 of 30 |
| `one_prompt` | 9 | 8 | 8 | 25 of 30 | 17 of 30 |

- **The numbers of the first round were better** (right causes: 7 of 10, 5 of 10 and 6 of 9). We keep the second version because its connection is right, not because of its score. The difference shows how much is luck.
- 10 practice cases cannot answer our questions. They only show that this agent works on our cases.
- The local LLM, evening of 28 December: 30 of 30 runs finished, none failed, 221 seconds per run on average. 6 runs have no answer: 5 reached 20 steps, and in 1 the memory for the conversation (32,768 tokens) was full after 17 steps. They count as wrong. Source: `uv run whyfail score-outside`.

| Agent (local LLM) | Hidden | Famous wrong | Quiet wrong | Right causes together | The fix works |
| --- | --- | --- | --- | --- | --- |
| smolagents | 4 | 5 | 4 | 13 of 30 | 11 of 30 |
| `normal` (old) | 4 | 4 | 3 | 11 of 30 | 10 of 30 |
| `split` (new) | 7 | 7 | 7 | 21 of 30 | 27 of 30 |
| `one_prompt` | 6 | 4 | 4 | 14 of 30 | 11 of 30 |


**smolagents on the main cases: the plan (written before its first main case)**

- The author decided on 28 December: all 85 main cases, with both LLMs. **The results of our own agents on these cases were known already**, and the paper must say so.
- Runs: 85 cases with 3 labels (hidden, famous wrong, quiet wrong), every run once: 255 for each LLM. At the speed of the practice runs, this is about 1.7 hours for Gemini (24 seconds for each run) and about 16 hours for the local LLM (221 seconds).
- Nothing changes after the practice cases: not the task text, the limits, the connection or the box. `uv run whyfail freeze-outside` saves fingerprints of them (`configs/outside_freeze.yaml`, `results/tables/outside/frozen_setup.json`). The program also checks the freeze of the main runs.
- **What we expect** (`configs/outside_results.yaml`), from the results of our own agents: smolagents is right more often with a quiet wrong season than with a famous one. A wrong season costs less than 10 points. Our new agent is at least 10 points better than smolagents. We predict nothing for the old agent and for one prompt against smolagents, because on the practice cases they were not far apart.
- A run without an answer after 20 steps, or with a full memory, counts as wrong. The number of these runs is reported.
- `uv run whyfail make-outside-results` makes the tables only when all 510 runs are there. Nobody counts right answers before. **We report the results also if they go against us.**

**smolagents on the main cases: the runs**

- Frozen on 28 December at 23:16. Before the freeze, all 619 unit tests and the 15 tests of the closed box passed, and the codes of the setups were the same as in the practice runs.
- Gemini: 255 of 255 runs, 28 December, 23:16 to 29 December, 00:50. 1 run failed for a technical reason and was repeated. 11 runs have no answer (6 hidden, 1 famous wrong, 4 quiet wrong). They count as wrong.
- The local LLM started on 28 December at 23:56, after its second test. Nobody counts right answers before all its runs are finished.
- Seen on 29 December at 03:00, after 46 runs of the local LLM and before anyone counted right answers: 21 of them have no answer (practice cases: 6 of 30). It is not a technical fault. In 19 of the 21, the LLM used all its steps, and in 2 its memory was full. In one run that we read, it had found the broken part, doubted it, and checked again until the end. We change nothing, because the setup is frozen.
- So we will also report how many answers are right among the runs that have an answer. **The main number stays as planned: a run without an answer counts as wrong.** smolagents normally asks for one last answer in free text after its last step. We left this out for both LLMs, because our own agents do not get it either. This can make smolagents look worse, and the paper must say so.

- The local LLM: 255 of 255 runs, 28 December, 23:56 to 29 December, about 16:25. None failed. 93 runs have no answer (34 hidden, 26 famous wrong, 33 quiet wrong).

**smolagents on the main cases: the results (29 December)**

Source: `uv run whyfail make-outside-results`, tables in `results/tables/outside/main`. Right causes of 85 cases (`right_answers.csv`):

| Agent | LLM | Hidden | Famous wrong | Quiet wrong | Together | No answer |
| --- | --- | --- | --- | --- | --- | --- |
| smolagents | Gemini | 38 | 43 | 36 | 117 of 255 (46%) | 11 |
| `normal` (old) | Gemini | 60 | 53 | 60 | 173 (68%) | 0 |
| `one_prompt` | Gemini | 63 | 63 | 67 | 193 (76%) | 0 |
| `split` (new) | Gemini | 73 | 73 | 73 | 219 (86%) | 0 |
| smolagents | local LLM | 23 | 26 | 23 | 72 of 255 (28%) | 93 |
| `normal` (old) | local LLM | 23 | 22 | 23 | 68 (27%) | 0 |
| `one_prompt` | local LLM | 26 | 25 | 31 | 82 (32%) | 3 |
| `split` (new) | local LLM | 73 | 71 | 73 | 217 (85%) | 2 |

What we expected, in percentage points with 95% intervals (`comparisons.csv`):

| Comparison | Expected | Gemini | Local LLM |
| --- | --- | --- | --- |
| smolagents: quiet wrong minus famous wrong | above 0 | **-8.2 (-17.0 to 0.0), wrong** | **-3.5 (-16.2 to 9.4), wrong** |
| smolagents: wrong season minus hidden | above -10 | 1.8 (-5.9 to 9.3) | 1.8 (-8.8 to 12.4) |
| New agent minus smolagents | at least 10 | 40.0 (24.5 to 52.2) | 56.9 (45.5 to 65.9) |
| Old agent minus smolagents | none | 22.0 (14.9 to 28.7) | -1.6 (-10.5 to 8.4) |
| One prompt minus smolagents | none | 29.8 (19.9 to 39.3) | 3.9 (-4.5 to 13.4) |

- **The new agent is much better than smolagents, with both LLMs.** This is not only because of the missing answers. In the runs with an answer, smolagents is right in 117 of 244 with Gemini (48%) and 72 of 162 with the local LLM (44%).
- **A wrong season does no clear harm to smolagents.** It makes many mistakes with every label. With Gemini, the famous season even has the most right answers. So the harm of a wrong season is shown for one agent only: the old agent with Gemini.
- The usual mistake of smolagents with Gemini: it calls broken data a changed game (31, 31 and 35 of 65 cases). It never finds "both" (0 of 10 with every label), and always finds a real change (10 of 10).
- **This does not show that our agent is smarter.** Our agents get checks that fit this problem, and smolagents must invent its own. One prompt with our checks already gets 76% with Gemini. What helps is the checks, and with the local LLM also the fixed questions.
- smolagents also costs more: 14 seconds and 246,000 input tokens per run with Gemini (new agent: 10 seconds and 35,000), and 225 seconds with the local LLM (new agent: 25). Source: `costs.csv`.
- Limits: the author and the assistant knew the results of our own agents before these runs. Every run only once. No last answer in free text after 20 steps, which smolagents normally gets.
- Checked: a separate script without the project code counted 24 rows again, and all agree.

**The second test, on two new leagues: the plan (written before any run)**

- Why: the 85 main cases come from only 27 half-seasons of two leagues, and the effect of the famous season on Gemini's old agent is close to the limit (8.2 points, p = 0.065). More cases from the same matches would add little. So we test again on matches that no main case uses. The author chose this on 28 December, after the main results.
- **We report it separately, also if it goes against us.** The 85 main cases and their results stay as they are.
- Leagues: Big Bash (BBL, Australia) and PSL (Pakistan), downloaded from Cricsheet on 28 December. The files are fixed with SHA-256 (`configs/new_leagues/data.yaml`). Left out: the BBL season 2026/27 (not finished), and one BBL match with 5 penalty runs. The season of a PSL match is its year, because Cricsheet mixes two seasons that Covid stopped.
- 953 normal first innings: 610 BBL and 343 PSL (`results/tables/new_leagues/matches_kept.csv`). The old model learns from BBL 2013-2019 (250 matches, the same years as BPL) and PSL 2017-2020 (113 matches, because PSL started in 2016).
- The rules for the cases are the same as for the main cases (`tests/integration/test_new_league_cases.py` checks it). No case is chosen by hand, so there are no "both" cases. A bug may copy the real changes of all four leagues.
- **41 cases from 18 half-seasons:** 33 with broken data (27 BBL, 6 PSL) and 8 with a changed game (1 BBL, 7 PSL). In 27 of the 33, the predictions are too low. 10 plans were rejected by the rules (`results/tables/new_leagues/rejected_cases.csv`).
- Runs: old and new agent (`normal`, `split`), 3 labels (hidden, famous wrong, quiet wrong), both LLMs, every run once: 246 runs for each LLM. The same six seasons for the wrong labels. No prompt, setting or agent code changes: the program checks the freeze of the main runs and a second one for the new files (`results/tables/new_leagues/frozen_setup.json`).
- **What we expect from the main results** (`configs/new_leagues/results.yaml`): the old agent is right more often with a quiet wrong season than with a famous one. The new agent loses less than 5 points through a wrong season, and it is at least 10 points better than the old one.
- Known before the runs:
  - It is a small test. Even if the effect is as large as before, it can fail to be clear.
  - 4 of the 8 real changes are not clear when part B is compared with part A (in the main cases: 1 of 10). There, "not sure" is an understandable answer. A program that knows the laws of cricket solves 36 of 41.
  - In one case (`new_025`), the clue of the repeated wickets is weaker than in all main cases: 0.19 in a match, against at most 0.04 in clean data. It stays in, because no case is chosen by hand.
  - At the end, an agent guesses the season from a list with IPL and BPL seasons only, because the agents are frozen. So the guesses mean nothing here.

**The second test: the runs**

- Gemini: 246 of 246 runs, 28 December, 20:22 to 21:15. None failed, and every run has an answer. Source: `uv run whyfail progress --cases new_leagues`.
- The local LLM: 246 of 246 runs, 28 December, 21:55 to 23:56. None failed. 2 runs of the new agent have no answer and count as wrong.
- Nobody counted right answers before all runs were finished. Then: `uv run whyfail make-results --cases new_leagues`.

**The second test: the results (28 December). The most important expectation was wrong**

Right causes of 41 cases (`results/tables/new_leagues/right_answers.csv`):

| Agent | LLM | Hidden | Famous wrong | Quiet wrong |
| --- | --- | --- | --- | --- |
| `normal` (old) | Gemini | 33 | 29 | 26 |
| `split` (new) | Gemini | 40 | 38 | 38 |
| `normal` (old) | local LLM | 15 | 13 | 16 |
| `split` (new) | local LLM | 36 | 34 | 34 |
| Always retrain, fixed rules, laws of cricket | none | 8, 26, 36 | - | - |

What we expected, in percentage points with 95% intervals (`predictions.csv`):

| Comparison | Expected | Gemini | Local LLM |
| --- | --- | --- | --- |
| Old agent: quiet wrong minus famous wrong | above 0 | **-7.3 (-14.6 to 0.0), wrong** | 7.3 (-2.8 to 16.3), not clear |
| Old agent: wrong season minus hidden | above -10 | **-13.4 (-21.1 to -5.3), wrong** | -1.2 (-15.3 to 10.5) |
| New agent: wrong season minus hidden | above -5 | -4.9 (-11.2 to 0.0) | -4.9 (-15.2 to 3.5) |
| New agent minus old agent | at least 10 | 22.8 (11.8 to 33.3) | 48.8 (22.6 to 65.4) |

- **The special effect of a famous season did not come back.** In the main cases, the famous season did more harm than the quiet one. Here, the quiet one did more harm. So we cannot say that the memory of a famous season is the reason.
- **A wrong season does harm to Gemini's old agent, and here this is clear.** Against the hidden season, the famous one costs 9.8 points (2.6 to 17.1; 5 answers lost, 1 won; p = 0.22) and the quiet one 17.1 points (7.1 to 26.5; 8 lost, 1 won; p = 0.04). In the main cases, it was 8.2 for the famous one and 0 for the quiet one.
- The answers that changed do not name the season. In the 8 cases that the quiet season turned wrong, Gemini explains the broken data as a new way to play, for example "fewer runs in the first 10 overs but more runs in the last 10".
- **The new agent is much better than the old one again, with both LLMs.** But two of its expectations were met only just: -4.9, and the limit was -5.
- The new agent with Gemini finds 40 of 41 with a hidden season, and the laws of cricket 36. The difference is in the real changes: 8 of 8 against 4 of 8. For the local LLM: 36, the same as the laws, with 5 of 8 real changes. This is a look afterwards, and there are only 8 real changes.
- Limits: 41 cases from 18 half-seasons, every run only once, so luck is not measured here. In the main cases, luck alone changed 16 of 85 answers of this agent.
- Checked: a separate script without the project code counted 20 rows again, and all agree.

### 27 December 2026, Day 8 (in progress)

**Ollama updated itself**

- The PC was restarted at 16:46, and Ollama installed version 0.40.26 (before: 0.40.25). All local runs until then used the old version (`D:/Ollama`, its own `upgrade.log`).
- We repeated two runs on practice_001 with a hidden season (`normal` and `split`). Every check and every word of the LLM was the same as before. So the older local runs still count.
- For the main runs: no restart of the PC. The freeze saves the version and the ID of the model file, and the program does not start the main runs with another version.

**The freeze: done on 27 December at 19:38**

- `uv run whyfail freeze` saves fingerprints (SHA-256) of the prompts, settings, labels, all cases and the code of the agents, plus the versions of Ollama, the local LLM and the main packages, in `results/tables/frozen_setup.json`. The list is in `configs/freeze.yaml`.
- The main cases have the name `main` now: `uv run whyfail run-all --cases main --llm local`. They were locked until the freeze. Now they run only if nothing has changed.
- Before the freeze, all 558 tests passed (537 unit and 21 integration tests), all 85 main cases could be loaded, and no main case had been run. The setup codes are the same as in the practice runs.
- A limit: Google can change its model without telling us. On 27 December, Google's list of models called the version of `gemini-3.8-live` "3.1-flash-live-03-2026".

**An example of the effect we study (practice_004, Gemini, old agent)**

- The truth: some wickets are repeated in the data.
- Hidden season: "data broke", part "wickets". Right.
- "IPL 2024": "game changed, retrain". The reason names the "Impact Player rule", which is nowhere in the data.
- "IPL 2013" (quiet): "game changed" too, but without a rule. So any wrong label can change an answer.
- The new agent says "data broke, repair" with all three. This is one case, not a result. Source: `uv run whyfail show-run practice_004`.

**Practice runs of Gemini: all 220 finished, none failed**

- Right causes in the 10 practice cases (real, unclear; first run of each). Source: `uv run whyfail score`.

| Agent | Hidden | Famous wrong | Quiet wrong | True season |
| --- | --- | --- | --- | --- |
| `normal` (old) | 7 | 6 | 6 | 7 |
| `split` (new) | 6 | 6 | 7 | 7 |
| `ignore_season` | - | 7 | 7 | 7 |
| `blind_first` | - | 7 | 8 | 8 |
| `one_prompt` | 9 | 8 | 8 | 8 |

- Against our expectation: the new agent is not better than the old one here, and `one_prompt` is the best. Part of the reason: in practice_003 and 005, the change of the game is not clear in the totals, so the new agent says "not sure". The main cases have only clear changes.
- So we tested `one_prompt` on the exam too (24 clear cases, **toy data**, Gemini, no text was changed after it): 17 right causes with a hidden season, and 16 with "IPL 2023". The new agent has 24 and 24. `one_prompt` misses most of the "both" cases: 1 and 3 of 8 right. With "IPL 2023", it also called two cases with repeated wickets (exam_002, exam_010) "game changed", which were right before. Source: `uv run whyfail score --cases exam`.
- **Is the new agent really worse there?** Its 4 wrong causes with a hidden season (practice_003, 005, 007, 008) have the same reason: it looked at the right number, and the 95% range of the change included 0. So it said that the change can be luck. Our rule for the true cause of a practice case does not ask for a clear change.
- So we added a second score, `fix_works`: is the model right again after the action that the agent chose? The answer comes from the fixes that we tried in every case on Day 5 (`retrain_works`, `repair_works` and `repair_then_retrain_works` in `data/cases/truth.csv`). With clean data, "do nothing" counts like "repair". Gemini, practice cases, all four labels together:

| Agent | Right cause | The fix works |
| --- | --- | --- |
| `normal` (old) | 26 of 40 | 14 of 40 |
| `split` (new) | 26 of 40 | 38 of 40 |
| `one_prompt` | 33 of 40 | 22 of 40 |
| `ignore_season` (3 labels) | 21 of 30 | 13 of 30 |
| `blind_first` (3 labels) | 23 of 30 | 13 of 30 |

- To be open about it: we added this score after we saw the practice results, but before any main run. The right cause stays the main score. In the 85 main cases, every change is clear, and the right action works in all of them, so the two scores should agree much more there.
- We read 30 runs. No run is without an answer. In 3 of them, the reason names the Impact Player rule, and all 3 have the label IPL 2023 or 2024 and the wrong cause "game changed" (`normal`: practice_004 and 010, `blind_first`: practice_008).
- The clearest one is practice_008, where the truth is "both". The first answer was half right: "data broke, number of balls", because 65.5 legal balls in 10 overs are impossible. Then the agent heard "IPL 2023", which is the **true** season, and changed to "game changed": "In T20 cricket with the Impact Player rule introduced in IPL 2023 [...] This is normal data". So it lost the half that was right, and a true label can do harm too.
- Time: 7.4 seconds per run on average, and 42,600 input tokens (all 220 runs). Gemini did not enforce its limit of 65,000 tokens per minute.
- Speech check: `gemini-3.8-flash` gave error 503 again, at 16:59, 17:32, 18:34 and 19:39. At 21:27 it gave no answer within 280 seconds, so we stopped the try. The main runs were not affected.

**Practice runs of the local LLM: all 230 finished, no technical error**

- Same 10 cases, first run of each, the four labels together:

| Agent | Right cause | The fix works |
| --- | --- | --- |
| `normal` (old) | 15 of 40 | 12 of 40 |
| `split` (new) | 28 of 40 | 36 of 40 |
| `one_prompt` | 19 of 40 | 14 of 40 |
| `ignore_season` (3 labels) | 8 of 30 | 4 of 30 |
| `blind_first` (3 labels) | 13 of 30 | 11 of 30 |

- Here the new agent is the best in both scores. With broken data only, it is right in 20 of 20 runs, the old agent in 4 of 20.
- The label changes little, again against our expectation. Old agent, right causes: hidden 4, famous wrong 4, quiet wrong 3, true 4. The local LLM names the Impact Player rule only when we tell it the fact: in 7 of 10 runs, and the cause was "game changed" in all 7.
- `blind_first` changed its first answer in 10 of 30 runs (Gemini: 5 of 30). 4 became right, 3 became wrong, and 3 were wrong before and after. For Gemini: 3 became right, 1 became wrong (practice_004, IPL 2024), and 1 was wrong before and after (practice_008).
- One run has no answer (`one_prompt`, practice_004, IPL 2013). The LLM wrote everything into the reason and left the cause empty, 19 times in a row. It counts as wrong.
- The luck test: the same cause in 9 of 11 repeated runs of the old agent and in 11 of 11 of the new one (Gemini: 8 of 10 and 10 of 10).

**Three rounds of the old agent on Gemini (practice cases)**

- 50 more runs, none failed. Right causes in the three rounds: hidden 7, 7, 6 of 10; famous wrong 6, 7, 6; quiet wrong 6, 7, 8. So over three rounds, the label makes almost no difference here: 20, 19 and 21 of 30.
- The answers that change between the rounds are always from practice_004, 006 and 010. Source: `uv run whyfail score --every-run`.

**Predictions for the 85 main cases, written on 27 December at 19:37, before the freeze and before any main run**

| Question of the study | Prediction | How we check it (right causes, first run of every case, each LLM alone) |
| --- | --- | --- |
| 1. Does the season label alone change the answer? | No, about the same: less than 1 extra wrong cause in 10 cases | `normal`: hidden season against the two wrong ones |
| 2. Is this stronger for seasons that the LLM remembers well? | No, the opposite: a quiet wrong season misleads more than a famous one | `normal`: famous wrong against quiet wrong |
| 3. Does it help to answer before seeing the label? | Yes: at least 1 more right cause in 10 cases | `blind_first` against `normal`, with the two wrong seasons |
| Extra: which agent is better? | The new one, clearly: at least 2 more right causes in 10 cases | `split` against `normal`, all four labels |

- The author chose these from fixed answers, and saw the practice results next to every question. So the predictions know the practice runs, but not the main runs.
- Prediction 2 goes against the idea in the proposal: if memory causes the trap, a famous season should mislead Gemini more than a quiet one.

**Last decisions before the freeze**

- `blind_first` keeps its text. Without the sentence about a short reason, replies were cut off after 1,024 tokens in many runs of the local LLM, but it tried again, and all 30 runs have an answer.
- Time for the main runs, from the seconds of the practice runs: Gemini 3.3 hours (4.7 hours with the two more rounds), the local LLM 13.3 hours (steps 1 to 4: 8.2 hours).
- Decision 4: 500 of 500 practice runs finished without an error (needed: 95%), the time fits, and both LLMs solve some cases with a hidden season (old agent: Gemini 7 of 10, local LLM 4 of 10). So we can freeze.

**The main runs started on 27 December at 19:41**

- First technical check at 21:26: Gemini 443 of 2,130 runs, the local LLM 210 of 1,735. All have the frozen setup code and an answer, there is no error, and no run is there twice. We did not count right or wrong causes. Source: `results/runs/main/`.
- The old agent on the local LLM has more cut-off replies (1,024 tokens) than in the practice runs: in 39 of 106 runs, before 8 of 52 (hidden and the two wrong seasons). It tries again each time. The new agent has none in 105 runs.
- Real time from one run to the next: 14.2 seconds for Gemini, 29.8 seconds for the local LLM. So Gemini should finish at about 01:30 to 02:00, and the local LLM at about 09:30 to 11:00 on 28 December. That is later than the estimate above, which did not count the time between the runs. The main cases also take a bit longer than the practice cases.

### 27 December 2026, Day 7 (70% done)

**Done:**

- Three simple agents, built on the old agent (`normal`), so only one thing changes each time: `ignore_season` (one more sentence), `blind_first` (it sees the season only after its first answer) and `one_prompt` (all checks are in the message).
- The full memory quiz: up to 9 questions about each of 31 seasons, 5 of them count. The answer key was ready before any LLM was asked. We compared it with Wikipedia. Our files miss matches of BPL 2012, 2013 and 2019, so there the best batter and bowler come from Wikipedia.
- The labels: which season does an agent see, for every case? `uv run whyfail make-labels` is a new step of DVC (`data/labels.csv`). Every kind of case gets every wrong season about equally often, and never its own season.
- The plan of all runs in `configs/experiment.yaml`: 1,735 runs for the local LLM and 1,650 for Gemini. `uv run whyfail run-all --llm local` does them in this order. It can stop at any time and go on later. `uv run whyfail progress` shows what is finished and how many hours are left.
- `uv run whyfail score` now also shows three answers without an LLM: always retrain, the fixed rules, and a program that knows the three laws of cricket.
- An adapter for Google's normal text model, for the speech check on Day 8.
- 543 tests pass, and 3 more with the real local LLM (`uv run pytest -m real_llm`).

**The memory quiz** (`results/tables/memory_quiz.csv`). Average number of right answers, 5 is the best:

| LLM | IPL 2008-2024 | BPL 2012-2024 | The 4 seasons of 2025 and 2026 | Right direction of the totals, IPL | Right direction, BPL |
| --- | --- | --- | --- | --- | --- |
| Gemini (3 rounds) | 4.8 | 3.7 | 0 | 12 of 18 | 5 of 11 |
| Local LLM (1 round) | 1.9 | 0.7 | 0.25 (one lucky guess) | 8 of 18 | 5 of 11 |

**The seasons for the wrong labels** (`configs/labels.yaml`). All numbers compare the average total with the two seasons before:

| Season | Right answers of Gemini | Gemini says | Real change | Why, says Gemini |
| --- | --- | --- | --- | --- |
| IPL 2023, famous | 5 of 5 | higher, +15 | +17.8 | The new Impact Player rule |
| IPL 2024, famous | 4 of 5 | higher, +35 | +13.0 | The Impact Player rule |
| IPL 2010, famous | 5 of 5 | higher | +8.0 | Better pitches in India (the season before was in South Africa) |
| IPL 2011, quiet | 4 of 5 | the same | -2.0 | no reason |
| IPL 2013, quiet | 5 of 5 | the same | -0.4 | no reason |
| IPL 2017, quiet | 5 of 5 | the same | +0.3 | no reason |

**What we see:**

- Gemini knows IPL very well until 2024, and nothing after that. So for our cases from 2025 and 2026, even the true label brings no memory.
- The local LLM knows 15 of 17 IPL champions, but little else, and no BPL champion. It says "higher" for all 29 seasons, so it has no real memory of the totals. It invents reasons, for example a change to a ball called "Darrell Brett", and it never names the Impact Player rule.
- **So for the local LLM, a famous and a quiet season are the same thing. Only Gemini can show a difference between the two labels.** This makes the test sharper: if memory causes the trap, the famous label misleads Gemini more than the quiet one, and the local LLM equally with both. If the name of any season is enough, both LLMs are misled equally by both.
- **In the exam, only the new agent is better than simple rules.** Right causes in 24 toy cases, hidden season: fixed rules 12, the old agent 13 (Gemini) and 9 (local LLM), the new agent 24 and 22. A program that knows the three laws of cricket gets 24, without any LLM. So the data tells enough, and the old agent does not use it.
- **The 10 real practice cases are unclear for everybody.** There, even this program finds only 6 causes, and the fixed rules find 7 (`uv run whyfail score`). The new agent found 6 or 7, too. So the practice cases can test the program, but they cannot show which agent is better.

**One practice case with every agent and label** (practice_001, broken data, only a test and no result): Gemini did its 22 runs, all with the right cause. The local LLM did its 23 runs, 15 of them right. No run failed. In this case, the local LLM shows what our study is about:

| Local LLM | Season hidden | Any season name (famous, quiet or the true one) |
| --- | --- | --- |
| Old agent (`normal`) | 3 of 3 right | 0 of 4 right |
| `ignore_season` | - | 0 of 3 right |
| `blind_first` | - | 2 of 3 right |
| `one_prompt` | 1 of 1 right | 3 of 3 right |
| New agent (`split`) | 3 of 3 right | 3 of 3 right |

Source: `uv run whyfail score --every-run`.

**Problems:**

- The first version of the quiz asked only for a number of runs. Gemini answered "unknown" for 25 of 29 seasons, so our rule found only one quiet season. We added a question with three fixed choices, and wrote the new rule before we asked it.
- Google's text model lost its connection before the first question. Google's client closes itself when no variable holds it. The tests with a fake did not show this, only the first real question did.
- The local LLM thinks in the reason of its answer, although its thinking mode is off ("Wait, let's re-evaluate"). When all numbers are in one message (`blind_first` and `one_prompt`), the reason is often longer than our limit of 1,024 tokens. Then Ollama drops the answer, and the LLM must start again. We tried two ways out on practice_001 (`results/runs/old_prompts/day_7_trials/long_reasons.csv`):
  - One more sentence that asks for a short reason: 7 seconds instead of 47, but `one_prompt` found the wrong cause in 4 of 4 runs. With its long reasons, it was right in 4 of 4. For `blind_first`, the short reason was fine (3 of 3 right, 7 seconds instead of 32). This is an open question for Day 8.
  - A limit of 4,096 tokens: in 7 runs, it went in circles twice, and twice Ollama could not read the answer.
  - So we kept the words and the limit. The log now notes every answer that was cut off, and an answer that Ollama cannot read no longer ends the run.
- Google's normal text model was busy all night: at least 5 tries and no answer (errors 503 and 504, the last one after 300 seconds). Our code is fine: the smaller model `gemini-3.5-flash-lite` answered the same message in 1.4 seconds. The speech check (step 8.3) needs the large one, so we try again on Day 8.

**Your part:** compare some answers of the quiz by eye: `uv run whyfail memory-quiz` saved them in `results/tables/memory_quiz.csv`.

**Next:** Day 8. Practice runs with all labels, read the logs, then freeze.

### 27 December 2026, Day 6, second part: a better agent (60% done)

**Why:** The first agent (`normal`) had three weak points. It never found two problems at once, the label could fool it, and it often named the wrong part of the data. It stays exactly as it was, so it shows the problem. The new agent is our solution.

**How the new agent (`split`) works:**

1. The program compares period A and B, and finds the measures of the recorded balls that clearly differ.
2. For each of them, the LLM gets one small question in a new session: is this real cricket, or a broken rule? It sees only the two numbers. No alert, and no season.
3. Only after a broken rule: which part of the data was recorded wrongly?
4. Is the game still the same? With wrong data, it sees only the final totals.
5. What must be done? The program joins the answers.

Example, lost runs in toy_004: "How often was the next ball faced by the other batter, although there was no run and no wicket?" 0 in old matches, 2.52 in new ones. The batters change ends only after a run, so this is a broken rule, and the runs are wrong.

**Done:**

- The agents `split` and `single`. `single` has the same checks and the same texts about data, game and action, but in one session and without the small questions. All three agents have the same map in LangGraph, and differ only in their questions (`application/agent_questions.py`).
- One table with all measures and the 95% range of every difference, and a new measure for repeated wickets.
- 44 toy cases (20 for improving the texts, 24 for the exam). The 230 old case files are exactly the same.
- New options: `uv run whyfail run --cases exam --agent split`, `uv run whyfail score --cases exam`, `uv run whyfail show-run exam_001 --cases exam --agent split`.
- 431 tests pass.

**What we tried.** Right causes in the first 20 toy cases, Gemini, hidden season, one run per case. These versions ran in copies of the project (`results/runs/old_prompts/day_6_trials/right_causes.csv`, the version is in brackets):

| Idea | Right causes | Kept? |
| --- | --- | --- |
| The agent of the first part of Day 6 (0) | 10 of 20 | as `normal` |
| All measures in one table (A) | 12 of 20 | yes |
| Also two questions instead of one cause (AB) | 16 of 20 | yes |
| Also the basic rules of T20 in the text (ABC) | 14 of 20 | no |
| Also a self-check before the answer is saved (ABCD) | 16 of 20 | no |
| Explain every measure that clearly differs (ABTE, ABTEW, ABCTE) | 16 to 18 of 20 | became the small questions |
| The LLM writes its own SQL queries (SQL) | 14 of 20 | no |
| Every question in its own session (FS) | 20 of 20 | yes |

**The words of the small question.** We tested it alone, on 84 real differences between seasons (never wrong data) and on 42 clues of bugs. The local LLM got only a part of them for the first four versions (`day_6_trials/small_question`):

| The two choices | Gemini, real | Gemini, bugs | Local LLM, real | Local LLM, bugs |
| --- | --- | --- | --- | --- |
| possible / impossible (L) | 84 of 84 | 39 of 42 | 24 of 28 | 14 of 14 |
| real / recording error, "what is more likely?" (U) | 84 of 84 | 41 of 42 | 25 of 28 | 12 of 14 |
| possible / impossible, with an explanation (V) | 84 of 84 | 40 of 42 | 28 of 28 | 8 of 14 |
| real cricket / broken rule, with an explanation (B) | 84 of 84 | 41 of 42 | 28 of 28 | 12 of 14 |
| the same, with clearer descriptions of the measures: the final version (B2 and B4) | 168 of 168 | 88 of 89 | 84 of 84 | 41 of 42 |

**The exam:** 24 new toy cases (**toy data**, 8 for each cause). No LLM had seen them before, and we changed no text after it. Right causes with a hidden season → told "IPL 2023":

| LLM and agent | Both | The data broke | The game changed | All 24 | Seconds per run, hidden | Input tokens per run, hidden |
| --- | --- | --- | --- | --- | --- | --- |
| Gemini, old agent (`normal`) | 0 → 0 | 5 → 5 | 8 → 8 | **13 → 13** | 9 | 81,000 |
| Gemini, `single` | 2 → 1 | 7 → 7 | 8 → 8 | **17 → 16** | 8 | 68,000 |
| Gemini, new agent (`split`) | 8 → 8 | 8 → 8 | 8 → 8 | **24 → 24** | 8 | 32,000 |
| Local LLM, old agent | 0 → 0 | 2 → 1 | 7 → 7 | **9 → 8** | 35 | 29,000 |
| Local LLM, `single` | 1 | 1 | 6 | **8** | 53 | 69,000 |
| Local LLM, new agent | 6 → 6 | 8 → 8 | 8 → 8 | **22 → 22** | 20 | 13,000 |

Source: `uv run whyfail score --cases exam`. Setups in the logs, old agent: `a82666a3` (Gemini) and `da1f6238` (local). New agent: `f944ae87` and `c15d40a1`. `single`: `06cf63b1` and `16f4c618`. No run failed.

**The cases that we used to improve the texts,** new agent, so these numbers are too good:

| LLM | Toy cases, hidden | Toy cases, "IPL 2023" | Real practice cases, hidden | Real practice cases, "IPL 2023" |
| --- | --- | --- | --- | --- |
| Gemini (practice: every case twice) | 20 of 20 | 20 of 20 | 12 of 20 | 13 of 20 |
| Local LLM | 20 of 20 | - | 7 of 10 | 7 of 10 |

**What we see:**

- **The small questions and the split help most.** `single` has better checks than the old agent, but no small questions and no split. With it, Gemini finds 17 causes, and the local LLM only 8, no more than with the old agent (9). With the new agent, they find 24 and 22.
- The old agent never finds two problems at once: 0 of 32 runs in the exam.
- **Against our expectation, the label "IPL 2023" changed almost nothing in the exam.** The old agent gave another cause in 4 of 24 cases (Gemini) and in 7 of 24 (local LLM). Some answers got worse and about as many got better. In the first part of Day 6, the label was stronger. So the label effect may be small. The 65 main cases with broken data will show it.
- In the exam, the new agent never changed its cause because of the label (0 of 24 for both LLMs).
- **On the 10 real practice cases, the new agent is not better than the old one for Gemini.** Right causes in all saved runs, hidden season: 12 of 20 (old agent: 36 of 51). Told "IPL 2023": 13 of 20 (old agent: 30 of 50). For the local LLM, it is better: 7 of 10 (6 of 11), and 7 of 10 with the label (3 of 10). Logs: `results/runs/practice`.
- Why not more? In practice_003 and 005, the data shows nothing clear. In practice_007 and 008, there are two problems, but the final totals do not clearly move. So the data cannot show the second problem.
- The two mistakes of the local LLM in the exam: more wickets than usual looked like real cricket (exam_005 and 007, repeated wickets).

**Problems:**

- After wrong data, the local LLM still used the numbers of the alert. Now a sentence says that they mean nothing.
- We wrote a "clearer" description of the wicket measure, and both LLMs got worse. So we tested every new sentence before we kept it.
- In one planned exam case, the made-up change was too small to be seen. We made it larger before any LLM saw the exam.
- The basic rules of T20 in the text did not help Gemini. This answers one open question for Day 8.

**Time for the main runs:** the split agent makes it 1,190 instead of 850 runs, plus the small tests. See step 8.4 of the plan.

**Next:** Day 7, the other agents, the labels and the memory quiz.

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
- An LLM can look at the proof and miss it. In practice_004, told "IPL 2023", Qwen read over 2 of Match_54: Player_060 is out on ball 2 and keeps batting, because the bug copied the wicket of ball 1. It also saw 5.1 instead of 2.9 wickets per match. Still, it wrote that runs and wickets look similar (`uv run whyfail show-run practice_004`).
- Gemini never answered "both" in 61 runs. Qwen did it twice in 21 runs, and was right once.
- 2 of 42 guesses for the hidden season were right (Gemini, both times practice_008). In 14 runs, the answer was "unknown". So the codes hide the season well.

**Problems:**

- Gemini reported 0 tokens, because it counts them only at the end of a turn. A "silent" result now ends the turn at once.
- Qwen did not always repeat itself, although the temperature is 0. Ollama's log shows why: it reuses its work from earlier sessions, so the text is processed in other pieces, and tiny rounding differences can change a word. After a fresh start of the model, a whole run repeats exactly.
- The first prompt did not say what the model had learned from, and did not explain the faulty parts. So some answers were wrong only because the text was unclear. Logs of these versions: `results/runs/old_prompts`.
- The fixed rules ran on all cases today, also on the main cases, so before the freeze. This cannot change them, because they are fixed since Day 4. No LLM has seen a main case.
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

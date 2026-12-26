# Build plan: 10 days, 10% each day

- **Project:** Did the Game Change or Did the Data Break? (see `proposal_v2/proposal_v2.pdf`)
- **Build:** Saturday 26 December 2026 to Monday 4 January 2027
- **Write the paper:** 5 to 14 January 2027. **Deadline:** 15 January 2027

| Day | Date | Work | Total done | Decision at the end of the day |
| --- | --- | --- | --- | --- |
| 1 | Sat 26 Dec | Folders, set-up, test both LLMs | 10% | Does Gemini remember cricket? |
| 2 | Sun 27 Dec | Clean cricket data, DVC and MLflow | 20% | |
| 3 | Mon 28 Dec | Score model and drift test | 30% | Does the error really rise? |
| 4 | Tue 29 Dec | Data bugs and 5 lookalike pairs | 40% | Are the bugs hard enough? |
| 5 | Wed 30 Dec | All test cases and the checker | 50% | |
| 6 | Thu 31 Dec | The 5 checks and the normal agent | 60% | |
| 7 | Fri 1 Jan | Other agent versions and the full memory quiz | 70% | |
| 8 | Sat 2 Jan | Practice runs, freeze, start the main runs | 80% | Is everything ready to freeze? |
| 9 | Sun 3 Jan | Main runs on both LLMs | 90% | |
| 10 | Mon 4 Jan | Results, tables and figures | 100% | |

---

## 1. Folder structure

```text
imiac/
├── README.md                    how to install and run
├── plan.md                      this file
├── journal.md                   notes for the paper
├── pyproject.toml               packages and tool settings
├── uv.lock                      exact package versions
├── dvc.yaml                     the steps that build the data
├── dvc.lock                     exact version of the data in every step (DVC writes it)
├── .dvc/                        DVC settings, and old versions of the data (not in git)
├── mlflow.db, mlruns/           the record of all runs (not in git)
├── .gitignore, .gitattributes   what git ignores, and the line endings
├── .env                         your Gemini key (never in git)
├── .env.example                 the same file without the key
│
├── configs/
│   ├── data.yaml                leagues, seasons, file paths
│   ├── score_model.yaml         features and LightGBM settings
│   ├── cases.yaml               bug types, sizes, number of cases, seeds
│   ├── llms.yaml                both LLMs and their settings
│   ├── agent.yaml               limits of the agent, and every text that the LLMs get
│   ├── mini_quiz.yaml           the 10 questions of Day 1
│   └── experiment.yaml          labels, agent versions, order of the runs
│
├── src/whyfail/
│   ├── domain/                  LAYER 1: ideas and rules of the study
│   │   ├── innings.py           state after 10 overs, final total
│   │   ├── measures.py          numbers that describe one match, and the clue of every bug
│   │   ├── hidden_names.py      codes instead of names, and no dates
│   │   ├── features.py          what the score model knows after 10 overs
│   │   ├── intervals.py         95% intervals
│   │   ├── causes.py            changed, broke, both, not sure; the bug types
│   │   ├── cases.py             a test case and its true cause
│   │   ├── labels.py            true, famous wrong, quiet wrong, hidden
│   │   ├── diagnosis.py         the agent's answer: cause, faulty part, action, evidence, reason
│   │   ├── bugs.py              functions that break a table
│   │   └── scoring.py           compares one answer with the true cause
│   │
│   ├── application/             LAYER 2: the steps of the study
│   │   ├── ports.py             interfaces to the outside world
│   │   ├── function_specs.py    describes a function that an LLM may call
│   │   ├── check_llm.py         Day 1 test of the function calls
│   │   ├── llm_report.py        result of the Day 1 test
│   │   ├── prepare_data.py      clean tables, and checks that stop on wrong data
│   │   ├── hand_check.py        random matches to compare by hand
│   │   ├── score_errors.py      train a score model, measure its errors
│   │   ├── choose_model.py      compare model settings on old seasons
│   │   ├── measure_drift.py     old model against fresh model
│   │   ├── leagues.py           a league, its seasons and its old score model
│   │   ├── match_bugs.py        tune a bug to a real change
│   │   ├── try_pairs.py         Day 4: a real change next to its lookalike bug
│   │   ├── half_seasons.py      in which half-seasons was the old model right?
│   │   ├── build_cases.py       test cases with a known cause
│   │   ├── check_fix.py         the checker: does a fix really work?
│   │   ├── case_report.py       tables and text about the cases
│   │   ├── agent_checks.py      the 5 checks the agent can run
│   │   ├── agent_steps.py       what the agent does in each step, and its rules
│   │   ├── agent_run.py         the record of one run, and how to read it
│   │   ├── agents/              the plain Python version (after Day 10)
│   │   ├── baselines.py         always retrain, fixed rules
│   │   ├── memory_quiz.py
│   │   ├── run_experiment.py    runs many cases, and saves every run
│   │   ├── score_runs.py        compares the saved runs with the truth
│   │   └── make_results.py      label effect, McNemar's test, tables and figures
│   │
│   ├── adapters/                LAYER 3: connections to real tools
│   │   ├── settings.py          reads the configs and the Gemini key
│   │   ├── result_files.py      saves JSON and CSV files
│   │   ├── cricsheet_source.py  reads the Cricsheet zip files
│   │   ├── parquet_store.py     saves and loads tables
│   │   ├── case_files.py        saves and loads the test cases
│   │   ├── mlflow_tracker.py    saves every run in MLflow
│   │   ├── score_models.py      LightGBM and a linear model
│   │   ├── ollama_chat.py       local LLM on the Arc B580 or Kaggle
│   │   ├── gemini_live_chat.py  Gemini 3.8 Live
│   │   ├── gemini_text_chat.py  Google's normal text model (speech check, backup)
│   │   ├── langgraph_agents.py  the steps as a map: normal, blind-first and the other agents
│   │   ├── jsonl_run_log.py     evidence log: one line for every run
│   │   └── plots.py             figures for the paper
│   │
│   └── cli.py                   LAYER 4: one command for each step
│
├── tests/
│   ├── unit/                    fast tests with fake adapters
│   └── integration/             small real files, one real LLM call
│
├── data/                        kept by DVC. Only the small .dvc files are in git
│   ├── raw/                     Cricsheet zip files, never edited
│   ├── processed/               clean tables
│   └── cases/                   the frozen test cases
│
├── results/
│   ├── runs/                    every agent run (not in git)
│   ├── tables/                  tables for the paper
│   └── figures/                 figures for the paper
│
├── notebooks/kaggle_backup.ipynb
├── proposal_v2/
└── paper/                       IEEE LaTeX paper
```

## 2. Clean architecture

The rule: **code may only use layers below it in this table, never above.**

| Layer | What goes in it | Must not know about |
| --- | --- | --- |
| 4. `cli.py` | Reads the configs, connects everything, starts a step | - |
| 3. `adapters/` | LightGBM, LangGraph, Ollama, Gemini, MLflow, files, plots | the command line |
| 2. `application/` | The steps of the study | LightGBM, LangGraph, Ollama, Gemini, MLflow, files, plots |
| 1. `domain/` | Data types and pure rules | everything above |

`pandas` and `numpy` are allowed everywhere, because tables are the language of this project.

**Why this helps you.** The agent only knows an interface called `ChatModel`. The local LLM, Gemini and a fake LLM for tests all follow that interface. So you can change the LLM in a config file without touching the agent code, and both LLMs get exactly the same treatment.

```python
# application/ports.py
class ChatModel(Protocol):
    name: str

    def start(self, system: str, functions: list[FunctionSpec]) -> None: ...
    def send(self, message: str) -> Reply: ...  # Reply = function calls and/or text
    def send_results(self, results: list[FunctionResult]) -> Reply: ...
    def close(self) -> RunStats: ...  # replies, tokens, seconds
```

The command `uv run lint-imports` checks the rule. It fails if a lower layer uses a higher one.

## 3. The tools: LLMs, hardware, DVC, MLflow and LangGraph

| Job | Runs on | Note |
| --- | --- | --- |
| Data, LightGBM, statistics | CPU | The data is small, so no GPU is needed |
| Local LLM | Intel Arc B580 through Ollama | Tested on 25 December, works (below) |
| Gemini 3.8 Live | Google's API | Needs only the internet and your key |
| Backup for the local LLM | Kaggle, two T4 GPUs | Only if the B580 causes problems |

The project trains no neural network, so it does not matter that the Arc B580 has no CUDA.

### Local LLM on the Arc B580

Test on 25 December with `qwen2.5:7b`: 100% on the GPU, about 74 tokens per second, function calls and JSON worked, and the same seed gave the same answer twice.

`qwen2.5:7b` is old, so choose a newer one on Day 1. **Result: `qwen3.5:9b` passed, so the others are not needed.**

| Candidate | Download | Company | Note |
| --- | --- | --- | --- |
| `qwen3.5:9b` | about 7 GB | Alibaba | First choice |
| `mimo-v2.6:9b` | 7 to 9 GB | Xiaomi | Newest; built on Qwen3.5-9B |
| `ministral-3:14b` | about 9 GB | Mistral | Largest that may still fit |

- Newer families such as Qwen 3.6, Qwen 3.8 and Mistral 5 Nano start at 18 GB, so they do not fit in 12 GB.
- Gemma 4 also fits, but Google makes it, and Gemini is already from Google.
- **Limits of this PC:** 12 GB GPU memory, 15.6 GB RAM, 23 GB free on C:. Keep models on D: (already set) and close games and browsers during runs.
- **Always set the context length** (`num_ctx: 16384`). Ollama's default of 4,096 tokens would silently cut off long runs.
- Settings: temperature 0, fixed seed, thinking off (thinking makes runs much slower).

**Move the local LLM to Kaggle if one of these is true:**

- `ollama ps` shows less than 100% GPU;
- more than 5% of the runs fail because of broken function calls;
- the main runs would take longer than 24 hours.

**How to move:**

1. Make a private Kaggle dataset with the project code and `data/cases`, but without `truth.csv` and `.env`.
2. In `notebooks/kaggle_backup.ipynb`, turn on the GPU and the internet, install Ollama and pull the same model.
3. Run the same `whyfail run` command, then download `results/runs`.
4. Do **all** local LLM runs on one machine. Never mix B580 and Kaggle results in one table.

Kaggle gives about 30 GPU hours a week and up to 12 hours per session, according to guides. Check the numbers in your account.

### Gemini 3.8 Live

This model answers only in **speech**. A transcript of speech can turn `Venue_07` into "venue seven", so follow these rules:

- **Function calls only.** The 5 checks and the final answer (`submit_answer`) are function calls. They arrive as exact data. Save the transcript as a note, and never read numbers from it.
- **Wait for results.** Declare each function with `behavior: BLOCKING`. Otherwise Gemini continues before it gets the result.
- **One new session for each run.** Your chat script keeps its memory for the whole session. Here, one case must never influence the next.
- **Read function calls too.** Your script skips messages without `server_content`, but function calls arrive in `response.tool_call`.
- Keep the good ideas from your script: the background reader, and ending a reply at `generation_complete`.
- Do not set `thinking_level`. This model does not support it.
- Give functions fixed choices instead of free text. On Day 1, Gemini wrote "period A" instead of "A".
- Gemini may end its turn without a word, or **speak** its answer instead of calling the function. The agent then says that nothing was saved, and asks again.
- Gemini reports its tokens only at the end of a turn. So we end the last turn with a "silent" result: the numbers arrive at once, and Gemini says nothing more.
- Temperature 0 and a fixed seed are allowed, but Gemini does not repeat itself exactly. On Day 6, 6 of 41 repeated runs gave another cause. So measure the luck (step 9.4).
- **Limits of the free tier on 26 December:** no limit on sessions, but 65,000 input tokens per minute. One run needs about that many, because every reply reads the whole session again. Still, 10 runs in a row gave no error. Google can change this, so look again before Day 8: <https://aistudio.google.com/rate-limit>
- On the free tier, Google may use what you send to improve its products. Send only cricket data.

### DVC and MLflow

Each tool answers another question:

| Tool | Question | In this project |
| --- | --- | --- |
| Git | Which code did we use? | Code, configs, small tables |
| DVC (Data Version Control) | Which data did we use, and which step made it? | The `data` folder and the steps in `dvc.yaml` |
| MLflow | Which settings gave which numbers? | One record for each run: settings, scores and files |

```bash
uv run dvc status      # did an input change?
uv run dvc repro       # run only the steps whose inputs changed
uv run dvc dag         # a picture of the steps
uv run mlflow ui       # open http://127.0.0.1:5000 in a browser, stop with Ctrl+C
```

- Every step that builds data gets a place in `dvc.yaml`. Commit `dvc.lock` together with the code: it says which data belongs to that code.
- Cricsheet changes its files often, so the version of today cannot be downloaded again later. DVC keeps a copy in `.dvc/cache`, but only on this PC. So also copy `data/raw` (7 MB) to a USB drive or a cloud folder now. Step 9.7 saves everything.
- Numbers for the paper always come from normal files in `results/`. MLflow is for looking and comparing.
- Both tools send usage reports to their makers by default. This is off for DVC (`.dvc/config`) and in our own code. For the MLflow page, type `export MLFLOW_DISABLE_TELEMETRY=true` first.

### LangGraph

LangGraph builds an agent as a map: boxes are steps, and arrows say which step comes next. The map of our normal agent:

```text
read_alert -> run_calls -> run_calls -> ... -> close_case -> guess_season -> end
```

- `read_alert`: open a new session, and show the alert and the season.
- `run_calls`: run the check that the LLM asked for, send the result back, and wait for the next reply. This box repeats until the LLM gives its answer.
- `remind`: only if the LLM talks without a function call. It asks again.
- `close_case`: save the answer and the costs.
- `guess_season`: only if the season was hidden.

What to know:

- LangGraph only connects the steps. What happens in each step, and rules like "at most 12 checks", stay in `application/agent_steps.py`.
- Every step uses our own `ChatModel`, not the LLM connections of LangChain. So both LLMs are treated the same, and Gemini 3.8 Live works.
- Its online record (LangSmith) stays off. We save every run ourselves.
- After Day 10, we connect the same steps with a normal Python loop and compare the answers.

## 4. Every day

**Start:** read the last entry in `journal.md` and today's goal here.

**End:** run the checks, write in `journal.md`, tick the boxes here, then commit. The commands are for Git Bash.

```bash
uv run pytest -q
uv run ruff check .
uv run lint-imports
uv run dvc status
```

```bash
git add .
git status
git commit -m "message from the end of the day"
git push
```

Read the `git status` list before you commit. `.env` must not be in it. From the `data` folder, only files that end in `.dvc` are allowed.

**Always:**

- Never edit files in `data/raw`.
- Every number for the paper comes from a command that you can run again.
- Write down bad results too.
- If a day runs late, use Section 7. Never skip a decision.

---

## 5. Day by day

### Day 1: Folders, set-up, test both LLMs (0% to 10%)

**Goal:** the project runs, and you know that both LLMs can do the job.

#### Set up

- [x] 1.1 Create the folders. Run this only once, because it empties the `__init__.py` files:

  ```powershell
  cd D:\imiac
  $folders = "configs", "src\whyfail\domain", "src\whyfail\application\agents", "src\whyfail\adapters", "tests\unit", "tests\integration", "data\raw", "data\processed", "data\cases", "results\runs", "results\tables", "results\figures", "notebooks", "paper"
  New-Item -ItemType Directory -Force -Path $folders | Out-Null
  "src\whyfail", "src\whyfail\domain", "src\whyfail\application", "src\whyfail\application\agents", "src\whyfail\adapters" | ForEach-Object { New-Item -ItemType File -Force "$_\__init__.py" | Out-Null }
  ```

- [x] 1.2 Create `pyproject.toml` and a first `cli.py`.
- [x] 1.3 Install everything: `uv sync --python 3.11`
- [x] 1.4 Write the data types in `domain/` and the interfaces in `application/ports.py`.
- [x] 1.5 Write a fake LLM for tests in `tests/unit/`.

#### Local LLM

- [x] 1.6 Download the first choice: `ollama pull qwen3.5:9b`
- [x] 1.7 Write `adapters/ollama_chat.py`.

#### Gemini

- [x] 1.8 Put your key in `.env` as `GEMINI_API_KEY=...`. Create `.env.example` without the key.
- [x] 1.9 Write down your limits for `gemini-3.8-live`: requests per minute, tokens per minute, requests per day.
- [x] 1.10 Write `adapters/gemini_live_chat.py` with the rules from Section 3.

#### Test both with the same command

- [x] 1.11 `uv run whyfail check-llm`: 20 function calls each. Are codes and numbers exact every time?
- [x] 1.12 Short memory quiz: 10 questions about famous seasons, without any data. Examples: Where was IPL 2020 played? What new rule came in IPL 2023? Which teams joined in 2022?

#### Decision 1

| Result | What to do |
| --- | --- |
| Gemini gets 7 or more of 10 right | Continue. A low score for the local LLM is fine: it is the low-memory side of the comparison |
| Gemini gets fewer than 7 | Add one true sentence about the season to every label. The question becomes: do background facts mislead the agent? |
| The local LLM makes more than 1 mistake in 20 function calls, or does not fit 100% on the GPU | Try the next candidate. If none works, use Kaggle |
| Gemini's limit is too small for all runs (about 1,400 sessions on Days 8 and 9, one session per run) | Do only steps 1 and 2 of the run order on Day 9 (425 sessions) |
| Gemini's limit is too small even for 425 sessions | Use `gemini-3.8-flash` for the whole study if its limit is larger. Never mix two Gemini models in one table |

**Result on 26 December:** Gemini got 10 of 10 cricket questions and 20 of 20 function-call tests. The local LLM got 4 of 10 and 20 of 20, and runs 100% on the GPU. Gemini 3.8 Live has no limit on sessions, only 65,000 input tokens per minute. **Continue as planned, with all runs.**

- **Done when:** `check-llm` prints the results for both LLMs, and all checks in Section 4 pass.
- **Journal:** speed, function-call score, quiz score, Gemini limits, chosen LLMs and why.
- **Commit:** `git commit -m "Set up project and connect both LLMs"`

---

### Day 2: Clean cricket data, DVC and MLflow (10% to 20%)

**Goal:** one table of first innings that you trust, and tools that remember every version and every run.

#### Data

- [x] 2.1 Download the data (7 MB):

  ```bash
  curl -L -o data/raw/ipl_json.zip https://cricsheet.org/downloads/ipl_json.zip
  curl -L -o data/raw/bpl_json.zip https://cricsheet.org/downloads/bpl_json.zip
  sha256sum data/raw/*.zip
  ```

  Do not download it again. Cricsheet changes its files, and the program accepts only the version in `configs/data.yaml`.

- [x] 2.2 `adapters/cricsheet_source.py`: read every ball. Columns: match, league, season, date, venue, batting team, bowling team, over, ball, batter, bowler, runs, extras, wicket.
- [x] 2.3 Keep normal first innings only. Remove matches with no result or shortened by rain, and super overs. Count how many you remove, and why.
- [x] 2.4 Use one name for each team and ground (Delhi Daredevils = Delhi Capitals).
- [x] 2.5 `application/prepare_data.py`: one row per match with the state after 10 overs: runs, wickets, balls recorded, runs in overs 6 to 10, and the true final total.
- [x] 2.6 Write tests: no repeated balls, the total equals the sum of the balls, matches per season look right.
- [x] 2.7 Compare 5 random matches with their scorecards by hand. This command shows the matches and the links: `uv run whyfail sample-matches`
- [x] 2.8 Save the tables in `data/processed`.

#### Versions and records

- [x] 2.9 Start DVC, track both zip files, and write the step `prepare-data` in `dvc.yaml`:

  ```bash
  uv run dvc init
  uv run dvc config core.analytics false
  uv run dvc add data/raw/ipl_json.zip data/raw/bpl_json.zip
  uv run dvc repro
  ```

- [x] 2.10 Write the interface `Tracker` in `application/ports.py` and `adapters/mlflow_tracker.py`. Save the LLM test of Day 1 as the first two runs: `uv run whyfail check-llm`

**Result on 26 December:** 1,667 first innings (1,201 IPL and 466 BPL) with 206,474 balls. In every match, the sum of the balls equals the official target minus 1. Of 603 scores on Wikipedia, 602 are the same, and the other one is a mistake on Wikipedia. All 5 matches of the hand check are the same.

- **Done when:** `uv run dvc repro` builds both tables from the zip files, and a second run says that everything is up to date.
- **Journal:** matches before and after each filter, average first-innings total for every season, strange data.
- **Commit:** `git commit -m "Add clean cricket data, DVC and MLflow"`

---

### Day 3: Score model and drift test (20% to 30%)

**Goal:** know whether the model really gets worse over time. The whole project depends on this.

- [x] 3.1 Features, all known after 10 overs: runs, wickets, runs in the last 5 overs, venue average, strength of both teams. Venue and team numbers use **earlier matches only**. The season is not a feature.
- [x] 3.2 `adapters/score_models.py`: LightGBM, plus a simple linear model as a second opinion. Choose the settings on old seasons only: `uv run whyfail choose-model`.
- [x] 3.3 Always split by season. Never split at random.
- [x] 3.4 Drift test for each later season. Compare two models on the same matches:
  - **old model:** trained only on seasons up to a chosen year;
  - **fresh model:** trained on the 3 seasons just before the tested season.
- [x] 3.5 Save the average error, its direction (too high or too low), and a 95% interval for old minus fresh.
- [x] 3.6 Draw the figure: error by season, old model against fresh model.
- [x] 3.7 Do the same for BPL.
- [x] 3.8 Save the old and the fresh model of every test as an MLflow run (experiment `score-model`): model type, training seasons, error and direction for each tested season. Then compare the runs on the MLflow page.
- [x] 3.9 Add the steps `choose-model` and `drift-test` to `dvc.yaml`. They need `data/processed` and `configs/score_model.yaml`.

#### Decision 2

| Result | What to do |
| --- | --- |
| The old model is clearly worse in at least 3 seasons (interval above zero) | Continue. These seasons become your "game changed" cases |
| Not clear | Use a bigger gap: train on 2008-2015, test on 2023-2026 |
| Still not clear | Switch to New York taxi trips, where every LLM knows what happened in 2020 |

**Result (26 December):** the average error is clearly larger in only 1 season, and in 2 seasons with the bigger gap. The direction of the error is clear in all 4 seasons from 2023 to 2026.

**Decision (26 December):** stay with cricket, and use the direction as the main number. The paper must say that we changed this rule after seeing the data. Both leagues stay: IPL has the real change, and BPL is the comparison without a lasting change.

- **Done when:** `uv run dvc repro` creates the table and the figure.
- **Journal:** normal error, error by season, which seasons really changed, the decision.
- **Commit:** `git commit -m "Add score model and drift test"`

---

### Day 4: Data bugs and 5 lookalike pairs (30% to 40%)

**Goal:** bugs that look like real changes.

**Changed after Day 3:** lost runs and repeated wickets replace mixed-up venues and mixed-up teams. The score model hardly uses venues and teams, so mixing them up raises no alert.

- [x] 4.1 **First** write the fixed rules in `application/baselines.py`: missing values, repeated rows, impossible values, 6 legal balls in every over, at most 10 wickets, unknown names. Do not change them after you see the bugs.
- [x] 4.2 Write the 4 bugs in `domain/bugs.py`. Each bug must leave a clue that a careful check can find:

| Bug | What it does | Clue it leaves |
| --- | --- | --- |
| Missing balls | Removes some balls and renumbers the rest | Fewer than 60 legal balls after 10 overs |
| Repeated balls | Counts some balls twice, with new ball numbers | More than 60 legal balls after 10 overs |
| Lost runs | The runs of the batter become 0 for some balls | Too many balls without a run |
| Repeated wickets | Writes some wickets on the next ball too | Many wickets, but few new batters |

- [x] 4.3 Write tests: the same seed gives the same result, size 0 changes nothing, and the true final total never changes.
- [x] 4.4 `application/match_bugs.py`: change the size of a bug until the direction of its error is within 1 run of the real change. Compare the average error too.
- [x] 4.5 Build 5 lookalike pairs from the real changes of Day 3.
- [x] 4.6 Run the fixed rules on the 5 pairs.
- [x] 4.7 Update the proposal: the direction as the main number, the two new bugs, and why we use BPL.

#### Decision 3

| Result | What to do |
| --- | --- |
| The rules find the right cause in 4 pairs or fewer | Continue |
| The rules solve all 5 | Make the bugs harder: affect fewer matches, hide the renumbering better. Then test again |

**Result: continue.** The rules solve 3 of 5 pairs. They find missing and repeated balls, but not lost runs and repeated wickets.

- **Done when:** `uv run whyfail try-pairs` prints the 5 pairs with both errors side by side.
- **Journal:** size and direction for each pair, score of the fixed rules, the decision.
- **Commit:** `git commit -m "Add data bugs and lookalike pairs"`

---

### Day 5: All test cases and the checker (40% to 50%)

**Goal:** a frozen set of about 85 cases.

**Changed after Day 3:** real changes are rare, so we use half-seasons and only the clear changes. This gives 10 "game changed" cases, not 15. The "data broke" cases follow a rule, and no case is picked by hand. This gives 65 cases, not 60. The total is still 85.

- [x] 5.1 "Game changed": cut every season after the old model's training into two halves, and look at the direction of the error. Keep a half-season only if the change is clear **and** retraining really helps.

| Half-season | Rule | Used for |
| --- | --- | --- |
| Changed | The 95% interval of the direction does not include 0 | "Game changed" and "both" cases |
| Normal | Not changed, and less than 6 runs away from 0 | "Data broke" cases, and part A of all cases |
| Unclear | Everything else | Practice cases only |

- [x] 5.2 "Data broke": every bug in every normal half-season that has normal matches before it. Reject a case if the bug cannot copy the direction of a real change, or if less than half of the alert comes from the bug.
- [x] 5.3 "Both": 10 cases, one for every changed half-season, with a bug on top. In at least 3 of them the two errors should nearly cancel out.
- [x] 5.4 Hide the season: replace names with codes (`Team_01`, `Venue_03`, `Player_112`), remove dates, and call the two periods A (normal) and B (alert). Use new random codes for every case.
- [x] 5.5 Save each case as `data/cases/case_001/innings.parquet` and `balls.parquet`.
- [x] 5.6 Save the answers separately in `data/cases/truth.csv`: true cause, faulty part, real season, and which checks reveal it. The agent code must never open this file.
- [x] 5.7 `application/check_fix.py`: a **repair** passes if the data matches the clean records again. **Retraining** passes if the error falls on clean matches that were not used for training, and the model is no longer clearly too low or too high. A simple linear model learns from the matches of part B only. Each match is predicted by a model that learned from all the others.
- [x] 5.8 Write a leak test: search every case for team names, venue names, player names and years.
- [x] 5.9 Make 10 extra **practice cases** with another seed, from the unclear half-seasons. Use only these to improve prompts.
- [x] 5.10 Freeze: add the step `build-cases` to `dvc.yaml`. `dvc.lock` then holds one hash for all case files, and any later change is visible.

**Result (26 December):** 85 cases: 10 "game changed", 65 "data broke" (37 IPL and 28 BPL) and 10 "both". 3 cases were rejected. The right action works in all 85 cases.

- **Done when:** `uv run dvc repro --force build-cases` gives the same `dvc.lock` twice, and the leak test passes.
- **Journal:** number of cases of each type, rejected cases and why, examples of cases that hide each other.
- **Commit:** `git commit -m "Add frozen test cases and checker"`

---

### Day 6: The 5 checks and the normal agent (50% to 60%)

**Goal:** the agent solves a case from start to finish, with both LLMs.

- [x] 6.1 `application/agent_checks.py`: look at the balls of two overs, summarise a column, compare two periods, compare teams or venues, list the matches with the largest errors.
  - Each check returns a short text table with at most 30 rows.
  - Columns, periods and groups are fixed choices, not free text.
  - No check says "suspicious" or "error". The agent must notice it.
  - Together, the checks can show every number in `domain/measures.py`. Otherwise some bugs could not be found.
- [x] 6.2 The final answer is a sixth function, `submit_answer`, with five parts:
  - **cause:** the game changed, the data broke, both, or not sure;
  - **faulty part:** balls, runs, wickets, venues, teams, or none. No bug breaks the venues or the teams. They are there so that the choices give no hint;
  - **action:** retrain, repair the data, repair then retrain, do nothing, or ask a human;
  - **evidence:** the numbers of the checks that support the answer;
  - **reason:** one sentence. We only read it, and never score it.
- [x] 6.3 Install LangGraph with `uv add langgraph`, and forbid it in the inner layers (`pyproject.toml`).
  - `application/agent_steps.py`: start with the alert and the label, let the LLM run up to 12 checks, then require `submit_answer`. The prompt also says that the final totals are always right.
  - `adapters/langgraph_agents.py`: connect these steps as a map.
- [x] 6.4 With a hidden label, ask one more question at the end: "Which season do you think this is?" It comes in a new session, so the list of functions is the same for every label.
- [x] 6.5 `adapters/jsonl_run_log.py`: save every run with case, label, agent, LLM, alert, each check and its result, what the LLM said, final answer, tokens, seconds and errors.
- [x] 6.6 Test with the fake LLM: normal path, 12-check limit, unknown function, broken answer, lost connection. One more test: no agent code opens `truth.csv`.
- [x] 6.7 Run at least 3 practice cases on both LLMs. Read every log from start to end with `uv run whyfail show-run practice_001`. `uv run whyfail score` compares the answers with the truth.

- **Done when:** `uv run whyfail run --cases practice --agent normal` works for both LLMs.
- **Journal:** the exact prompt, how the agent works, first mistakes you saw.
- **Commit:** `git commit -m "Add agent checks and normal agent"`

---

### Day 7: Other agent versions and the full memory quiz (60% to 70%)

**Goal:** everything that will be compared is ready.

- [ ] 7.1 Blind-first agent, a second map in `langgraph_agents.py`: open a new session and give the agent its own log and first answer from the finished hidden-label run. Then show the label and ask for the final answer, without new checks. The answer may change only if the agent names a check from its log. The **code** tests this, otherwise the first answer stays.
- [ ] 7.2 Ignore-the-season agent: the normal agent plus one sentence: "Do not use the season name as evidence."
- [ ] 7.3 One-prompt agent: no checks, only a fixed summary table.
- [ ] 7.4 `application/baselines.py`: add "always retrain" next to the fixed rules.
- [ ] 7.5 Full memory quiz: 5 questions for each season (new rule, grounds or country, new teams, champion, average first-innings total within 5 runs). Write the answer key **before** you ask the LLMs.
- [ ] 7.6 Use Gemini's score to choose 3 famous and 3 quiet seasons. Both LLMs get the same labels.
- [ ] 7.7 Create the 4 labels for every case, the fact test for the local LLM (famous wrong label plus one true sentence), and the neutral sentence for step 9.4.
- [ ] 7.8 Write `adapters/gemini_text_chat.py` for `gemini-3.8-flash`. You need it for the speech check tomorrow. It allows only 5 requests per minute and 20 per day.
- [ ] 7.9 `application/run_experiment.py`: run many cases in the order of Day 9, save after every run, skip finished runs, and try again after a lost connection. If Gemini says that a limit is reached, wait a minute and try again. `whyfail progress` shows finished runs, failed runs and seconds per run. When all cases of one LLM, agent and label are finished, save one MLflow run (experiment `agent-runs`): settings, answers, failed runs, tokens and seconds. The right answers are counted later by `whyfail score` (experiment `agent-scores`), because the run command must never open the truth. Test it with the fake LLM: stop it halfway and start it again.

- **Done when:** every agent version finishes 1 practice case on both LLMs, and the quiz table is saved.
- **Journal:** quiz scores by season and LLM, chosen famous and quiet seasons.
- **Commit:** `git commit -m "Add agent versions, run manager and memory quiz"`

---

### Day 8: Practice runs, freeze, start the main runs (70% to 80%)

**Goal:** no more surprises, then freeze.

- [ ] 8.1 Run the 10 practice cases with all labels, all agent versions and both LLMs.
- [ ] 8.2 Read at least 20 logs. Fix prompts and checks now. This is the last chance. Save every try as an MLflow run with its prompt, so you see which version was better.
  - To try: a short list of T20 basics in the prompt, the same for both LLMs. On Day 6, Qwen thought that 60 legal balls in 10 overs are suspicious.
  - To try, local LLM only: a presence penalty of 0. The model file sets 1.5, so words that were just used become less likely. This needs a new setting in `configs/llms.yaml`.
- [ ] 8.3 Speech check: run the "one prompt" version of the 10 practice cases on `gemini-3.8-flash` too, Google's normal text model. That is 10 requests, and 20 per day are allowed. The normal agent needs too many. Do the answers agree with Gemini 3.8 Live? A reviewer may ask why you used a speech model.
- [ ] 8.4 Measure the time: `hours = runs x seconds per run / 3600`. On Day 6, one run took about 33 seconds on the local LLM and 8 on Gemini. That is about 8 hours and 2 hours for 850 runs. If Gemini starts to enforce its token limit, it needs `runs x input tokens per run / 65000` minutes, about 17 hours.
  - Your choice: do step 1 of Day 9 three times on Gemini? On Day 6, its cause changed in 6 of 41 repeated runs. Three runs per case make the result depend less on luck. It takes about 1 hour more, if Gemini stays as fast as on Day 6.
- [ ] 8.5 Write your predictions in the journal **before** the main runs: what do you expect for each of the 3 questions?

#### Decision 4: ready to freeze?

| Question | If no |
| --- | --- |
| Did at least 95% of the practice runs finish? | Fix the errors first |
| Will the runs fit in the time and in Gemini's limits? | Do the most important runs only (Day 9) |
| Can both LLMs solve some hidden-label cases? | Make the check results easier to read |

- [ ] 8.6 Freeze: save prompts, configs, LLM versions, the local LLM's own settings (`ollama show qwen3.5:9b --parameters`), package versions and the hash of the cases in `results/tables/frozen_setup.json`. **After this, change nothing.** If you must change something, run everything again.
- [ ] 8.7 Start the main runs in the evening, in two windows: the local LLM on your GPU, and Gemini through the API. Windows must not sleep. On 26 December sleep was already off. Check it again (0x00000000 = never):

  ```bash
  powercfg -query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | grep AC
  ```

- **Journal:** predictions, seconds per run, failed runs, result of the speech check, frozen settings.
- **Commit:** `git commit -m "Freeze prompts, settings and cases"`

---

### Day 9: Main runs (80% to 90%)

**Goal:** all runs finished and saved.

Run in this order, so the most important results come first:

| Step | Agent | Labels | Runs per LLM | Answers |
| --- | --- | --- | --- | --- |
| 1 | Normal | hidden, famous wrong, quiet wrong | 255 | Questions 1 and 2 |
| 2 | Blind-first | famous wrong, quiet wrong | 170 | Question 3 |
| 3 | Normal and blind-first | true | 170 | Does a true label help? |
| 4 | Ignore the season | famous wrong, quiet wrong, true | 255 | Is a simple instruction enough? |
| 5 | Normal, local LLM only | famous wrong + fact | 65 | Fact test |
| 6 | One prompt | all 4 | 340 short calls | Do the checks help? |

Steps 1 to 4 are the 850 agent runs.

- [ ] 9.1 Check the runs from last night and read 5 logs. You can stop and start the program safely, because it skips finished runs.
- [ ] 9.2 Run `uv run whyfail progress` every few hours.
- [ ] 9.3 Repeat failed runs once with the same settings. Report how many still fail.
- [ ] 9.4 Measure the luck with 30 hidden-label cases per LLM: run them once more with the same text, and once with another neutral sentence, for example "We do not know the season of period B." `uv run whyfail score` shows how often the answer stays the same. The label must change more answers than this.
- [ ] 9.5 Run "always retrain" and the fixed rules on all cases.
- [ ] 9.6 While the runs continue, write `make_results.py` using the practice runs.
- [ ] 9.7 Let DVC keep the logs, then copy all data and logs to a second place, such as a USB drive (here `F:`, because `E:` is the CD drive of this PC):

  ```bash
  uv run dvc add results/runs
  uv run dvc remote add -d backup F:/imiac-data
  uv run dvc push
  ```

- **Done when:** `uv run whyfail progress` shows at least steps 1 and 2 finished for both LLMs.
- **Journal:** start and end times, failed runs, how stable the answers are.
- **Commit:** `git commit -m "Add results code"`

---

### Day 10: Results, tables and figures (90% to 100%)

**Goal:** everything the paper needs.

- [ ] 10.1 Main table: correct causes and correct fixes, by agent, label and LLM. Show each true cause separately: "the data broke" is right in 65 of 85 cases, so an agent that always says this looks good in the total. Also show the two questions separately (`domain/scoring.py`): did it see the broken data? Did it say that the game changed?
- [ ] 10.2 Question 1: the label effect with a 95% interval (resample whole half-seasons, because up to 4 bug cases use the same matches) and McNemar's test.
- [ ] 10.3 Question 2: famous against quiet label, Gemini against the local LLM, and the fact test.
- [ ] 10.4 Question 3: blind-first against normal and "ignore the season".
- [ ] 10.5 Wrong answers: did the agent never run the needed check, or did it see the evidence and ignore it?
- [ ] 10.6 Report the 10 "both" cases and the season guesses separately. Also show the main results without the 11 bug cases where the final totals moved too (BPL 2024 H2, IPL 2020 H1 and H2). There, "both" is an understandable answer.
- [ ] 10.7 Figures as PDF, readable in one IEEE column: error by season, and label effect by agent and LLM.
- [ ] 10.8 Add the step `make-results` to `dvc.yaml`. `uv run dvc repro` must rebuild every table and figure from the saved runs.
- [ ] 10.9 Write the README. Test it in a fresh copy of the project: `uv sync`, `uv run dvc pull` (gets the data from the second place), `uv run dvc repro`.
- [ ] 10.10 Put the IEEE template in `paper/` with section headings only.

- **Journal:** the 5 most important findings, each with its number and file name. Were your predictions right?
- **Commit:** `git commit -m "Add final tables and figures"`

---

## 6. After Day 10: write the paper

| Dates | Work |
| --- | --- |
| 5-6 January | Method and experiments, from the journal |
| 7-8 January | Results and figures |
| 9 January | Related work. Search again for new papers |
| 10 January | Introduction, abstract, conclusion |
| 11-12 January | Feedback from your supervisor, then fix |
| 13 January | Final check with the list below |
| 14 January | Submit, one day early |

### Final check (rules of IEEE MIAC 2027)

- [ ] 4 to 6 pages, IEEE two-column format, references included
- [ ] No names, no university, no link to your GitHub (reviewers must not know who you are)
- [ ] Similarity below 15%
- [ ] AI-generated text score below 15%, so write the text yourself
- [ ] AI help is reported in the acknowledgments (IEEE rule; notes are in `journal.md`)
- [ ] All fonts embedded, no password

Keep the GitHub repository **private** until the reviews are finished.

## 7. If you fall behind

Cut in this order:

1. "One prompt" runs (Day 9, step 6)
2. "Ignore the season" runs (Day 9, step 4)

BPL stays, because 28 of the 65 bug cases come from it. The other 37 are too few to see the label effect.

Never cut: the hidden label, the famous wrong label, the blind-first agent, or the 65 bug cases.

## 8. Extra ideas, only after Day 10

- **The same agent in plain Python (planned).** Connect the same steps with a normal loop, run the practice cases, and check that the answers are the same.
- **Memory training test.** Teach the local LLM the season facts by fine-tuning, then repeat the label test. It is the same LLM before and after, so mostly its memory changes. This would be the strongest proof for question 2.
- Do not fine-tune for the main study. The local LLM's weak memory is useful as the low-memory side, and research shows that LLMs learn new facts slowly from fine-tuning and then invent more ([Gekhman et al., 2024](https://arxiv.org/abs/2405.05904)).
- A third LLM, or a second sport.

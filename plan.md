# Build plan: 10 days, 10% each day

- **Project:** Did the Game Change or Did the Data Break? (see `proposal_v2/proposal_v2.pdf`)
- **Build:** Saturday 26 December 2026 to Monday 4 January 2027
- **Stage 2, 1 to 5 January 2027:** faults that the agent was not built for, see `plan_stage_2.md`
- **Write the paper:** 7 to 14 January 2027 (changed on 1 January, before: from 5 January). **Deadline:** 15 January 2027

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
│   ├── cases.yaml               bug types, sizes, seeds, and the cases that we chose by hand
│   ├── llms.yaml                both LLMs and their settings
│   ├── agent.yaml               limits of the agents, and every text that the LLMs get
│   ├── mini_quiz.yaml           the 10 questions of Day 1
│   ├── memory_quiz.yaml         the questions about every season, and the rule for the wrong labels
│   ├── labels.yaml              famous and quiet seasons, and one fact for the fact test
│   └── experiment.yaml          all runs of Day 9, in their order
│
├── src/whyfail/
│   ├── domain/                  LAYER 1: ideas and rules of the study
│   │   ├── innings.py           state after 10 overs, final total
│   │   ├── measures.py          numbers that describe one match, and the clue of every bug
│   │   ├── hidden_names.py      codes instead of names, and no dates
│   │   ├── features.py          what the score model knows after 10 overs
│   │   ├── intervals.py         95% intervals
│   │   ├── causes.py            the allowed answers: cause, faulty part, action; the bug types
│   │   ├── cases.py             a test case and its true cause
│   │   ├── labels.py            the kinds of labels: true, famous wrong, quiet wrong, hidden
│   │   ├── diagnosis.py         the forms that an agent fills in: one for every question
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
│   │   ├── agent_checks.py      the 5 checks the agent can run, and the clues
│   │   ├── agent_questions.py   the list of questions of every agent
│   │   ├── agent_steps.py       what an agent does in each step, and its rules
│   │   ├── agent_run.py         the record of one run, and how to read it
│   │   ├── agents/              the plain Python version (after Day 10)
│   │   ├── baselines.py         the fixed rules, never changed since Day 4
│   │   ├── simple_answers.py    always retrain, the fixed rules, and the laws of cricket
│   │   ├── memory_quiz.py       asks what an LLM remembers, and chooses the seasons
│   │   ├── make_labels.py       which season does an agent see, for every case and label?
│   │   ├── run_experiment.py    plans all runs, saves each one, skips finished ones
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
│   │   ├── langgraph_agents.py  the steps as a map, the same for all agents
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
│   ├── cases/                   the frozen test cases
│   └── labels.csv               the season that an agent sees, for every case and label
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
- **One new session for each question.** Your chat script keeps its memory for the whole session. Here, one case must never influence the next, and one question must not influence the other.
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

LangGraph builds an agent as a map: boxes are steps, and arrows say which step comes next. An agent is a list of questions, and every question gets its own session with the LLM. All our agents have the same map:

```text
open_session -> run_calls -> run_calls -> ... -> close_session -> open_session (next question)
                                                               -> guess_season -> end
```

- `open_session`: ask the next question in a new session.
- `run_calls`: run the check that the LLM asked for, send the result back, and wait for the next reply. This box repeats until the LLM gives its answer.
- `remind`: only if the LLM talks without a function call. It asks again.
- `close_session`: save the costs, and go on with the next question.
- `guess_season`: at the end, only if the season was hidden.

What to know:

- The agents differ only in their list of questions (`application/agent_questions.py`) and in the texts (`configs/agent.yaml`).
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
- [x] 5.9 Make 10 extra **practice cases** with another seed, from the unclear half-seasons. Use only these to improve prompts. (Added on Day 6: 20 toy cases and 24 exam cases from the same half-seasons, where every answer is sure.)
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

**Extra work: a better agent.** The normal agent had three weak points: it never found two problems at once, it was fooled by the label, and it often named the wrong part of the data. We searched for papers, tried many versions on practice cases, and kept what helped (`journal.md`, Day 6).

- [x] 6.8 `compare_periods` shows all measures at once, with the 95% range of every difference. The normal agent keeps its old check: one measure at a time.
- [x] 6.9 A new measure: how often a batter stays although there was a wicket. So every bug has one measure that shows it directly.
- [x] 6.10 Two questions instead of one: is the data right? Is the game the same? The program finds the cause from both answers.
- [x] 6.11 `application/agent_questions.py`: every question gets its own session. There are three agents now:

  | Agent | Questions |
  | --- | --- |
  | `normal` | What is the cause? |
  | `single` | Is the data right, and is the game the same? Both in one session |
  | `split` | One small question for every measure that clearly differs: is this real cricket, or a broken rule? Only after a broken rule: which part of the data is wrong? Then the game, then the action |

- [x] 6.12 Two sets of toy cases with a made-up change and a sure answer, in `configs/cases.yaml`. The real practice cases are too few and too unclear to compare agents.
  - `toy`: 20 cases for improving the texts.
  - `exam`: 24 cases with other sizes and half-seasons. **Never improve a text with them.**
- [x] 6.13 The exam: compare the three agents on both LLMs, with a hidden season and with a wrong one: `uv run whyfail run --cases exam --agent split`, then `uv run whyfail score --cases exam`.

- **Done when:** `uv run whyfail run --cases practice --agent normal` works for both LLMs.
- **Journal:** the exact prompt, how the agent works, first mistakes you saw, what helped and what did not.
- **Commit:** `git commit -m "Add agent checks and normal agent"`, then `git commit -m "Add a better agent with one question per session"`

---

### Day 7: Other agent versions and the full memory quiz (60% to 70%)

**Goal:** everything that will be compared is ready.

- [x] 7.1 Blind-first agent (`blind_first`): it opens a new session and gets its own log and first answer from the finished hidden-label run of the normal agent. Then it sees the label and gives the final answer, without new checks. The answer may change only if the agent names a check from its log. The **code** tests this, otherwise the first answer stays.
- [x] 7.2 Ignore-the-season agent (`ignore_season`): the normal agent plus one sentence: "Do not use the season name as evidence."
- [x] 7.3 One-prompt agent (`one_prompt`): it runs no checks. The program runs `compare_periods` for every measure, and all results are in the message.
- [x] 7.4 `application/simple_answers.py`: "always retrain", the fixed rules, and a program that knows the three laws of cricket. `uv run whyfail score` shows them next to the agents. An agent is only useful if it beats the first two.
  - The third one uses the same differences as the agents, and it is always right on the toy and exam cases. So it shows how much the data can tell. It is not a fair rival, because we wrote it for our bugs. The agents must know the laws without help.
- [x] 7.5 Full memory quiz, `uv run whyfail memory-quiz`. Every season gets the same 5 questions that count: champion, loser of the final, most runs, most wickets, and the average first-innings total within 5 runs. Four more questions show what the LLM believes: what was special, how much did the totals change, in which direction, and why? We wrote the answer key **before** we asked the LLMs (`configs/memory_quiz.yaml`).
- [x] 7.6 Use Gemini's answers to choose 3 famous and 3 quiet IPL seasons, with a fixed rule. Famous: it remembers higher totals, and this is true. Quiet: it remembers no change, and there was none. Both LLMs get the same labels.
- [x] 7.7 `uv run whyfail make-labels`, a step of DVC: the labels for every case, and the fact test for the local LLM (famous wrong label plus one true sentence). The neutral sentence for step 9.4 is in `configs/agent.yaml`.
- [x] 7.8 `adapters/gemini_text_chat.py` for `gemini-3.8-flash`. You need it for the speech check on Day 8. It allows only 5 requests per minute and 20 per day, so it waits between two requests. On 27 December, this model was too busy to answer (errors 503 and 504), but the same code got an answer from the smaller `gemini-3.5-flash-lite`.
- [x] 7.9 `application/run_experiment.py` follows the plan in `configs/experiment.yaml`: `uv run whyfail run-all --llm local`. It saves every run at once, skips finished runs, and repeats a failed run after a pause. The pauses get longer, from 1 minute to 1 hour. `uv run whyfail progress` shows finished runs, failed runs, seconds per run and the hours left. When all cases of one LLM, agent and label are finished, it saves one MLflow run (experiment `agent-runs`).

- **Done when:** every agent version finishes 1 practice case on both LLMs, and the quiz table is saved.
- **Journal:** quiz scores by season and LLM, chosen famous and quiet seasons.
- **Commit:** `git commit -m "Add agent versions, run plan, season labels and memory quiz"`

**Result (27 December):** Every agent finished practice_001 on both LLMs (Gemini 22 of 22 runs, the local LLM 23 of 23). Memory quiz, IPL 2008-2024: Gemini 4.8 of 5, the local LLM 1.9. Famous: IPL 2023, 2024 and 2010. Quiet: IPL 2011, 2013 and 2017. The local LLM says "higher" for every season, so only Gemini can show a difference between famous and quiet.

---

### Day 8: Practice runs, freeze, start the main runs (70% to 80%)

**Goal:** no more surprises, then freeze.

- [x] 8.1 Run the 10 practice cases with all labels, all agent versions and both LLMs, in two windows:

  ```bash
  uv run whyfail run-all --cases practice --llm gemini
  uv run whyfail run-all --cases practice --llm local
  ```

- [x] 8.2 Read at least 20 logs. Fix prompts and checks now. This is the last chance. Save every try as an MLflow run with its prompt, so you see which version was better.
  - Already tried on Day 6 (`journal.md`): T20 basics in the prompt, a sentence about two problems, a presence penalty of 0 for the local LLM. Only the second one helped, and the new agents have it.
  - Open question from Day 7: should `blind_first` ask for a short reason? On practice_001, the local LLM needed 7 instead of 32 seconds, and the answers were fine. `one_prompt` must keep its long reasons: with short ones, it was wrong (`journal.md`, Day 7).
- [x] 8.3 (done on 29 December with 8 of the 10 cases, because Google was too busy for the other 2) Speech check: run the "one prompt" version of the 10 practice cases on `gemini-3.8-flash` too, Google's normal text model: `uv run whyfail run --llm gemini_text --agent one_prompt`. That is 10 requests, and 20 per day are allowed. If Google is too busy (error 503 or 504), try it at another time of the day. The normal agent needs too many. Do the answers agree with Gemini 3.8 Live? A reviewer may ask why you used a speech model.
- [x] 8.4 Measure the time with `uv run whyfail progress`: it shows the seconds per run and the hours left. The practice runs gave this estimate for the main runs: about 3.3 hours for Gemini, and about 13.3 hours for the local LLM. Its steps 1 to 4 of Day 9 need about 8.2 hours, so one night. If Gemini starts to enforce its token limit, it needs `runs x input tokens per run / 65000` minutes, about 17 hours.
  - Decided on Day 8: the normal agent does every case three times on Gemini, with the hidden, famous wrong and quiet wrong season (step 8 of Day 9). In the practice runs, its cause changed in 2 of 10 repeated runs, and that of the split agent in none.
- [x] 8.5 Write your predictions in the journal **before** the main runs: what do you expect for each of the 3 questions?

#### Decision 4: ready to freeze?

| Question | If no |
| --- | --- |
| Did at least 95% of the practice runs finish? | Fix the errors first |
| Will the runs fit in the time and in Gemini's limits? | Do the most important runs only (Day 9) |
| Can both LLMs solve some hidden-label cases? | Make the check results easier to read |

- [x] 8.6 Freeze: `uv run whyfail freeze`. It saves fingerprints of the prompts, configs, cases and agent code, the versions of Ollama and the packages, and the local LLM's own settings in `results/tables/frozen_setup.json`. The list is in `configs/freeze.yaml`. Before the freeze, the main cases are locked. After it, they run only if nothing has changed. **After this, change nothing.** If you must change something, run everything again.
- [x] 8.7 Start the main runs in the evening, in two windows: the local LLM on your GPU, and Gemini through the API. Started on 27 December at 19:41.

  ```bash
  uv run whyfail run-all --cases main --llm local
  uv run whyfail run-all --cases main --llm gemini
  ```

  Do not restart the PC until they are finished, because Ollama installs its updates then. Windows must not sleep. On 26 December sleep was already off. Check it again (0x00000000 = never):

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
| 1 | Normal and split | hidden, famous wrong, quiet wrong | 510 | Questions 1 and 2, for the old and the new agent |
| 2 | Blind-first | famous wrong, quiet wrong | 170 | Question 3 |
| 3 | Normal, split and blind-first | true | 255 | Does a true label help? |
| 4 | Ignore the season | famous wrong, quiet wrong, true | 255 | Is a simple instruction enough? |
| 5 | Normal, local LLM only | famous wrong + fact | 85 | Fact test |
| 6 | One prompt | all 4 | 340 short calls | Does it help that an agent chooses its checks? |
| 7 | Normal and split, 30 cases | hidden again, and hidden in other words | 120 | How much does an answer change just by luck? |
| 8 | Normal, Gemini only | hidden, famous wrong, quiet wrong, two more rounds | 480 | The same answers with less luck |

These are 2,130 runs for Gemini and 1,735 for the local LLM (`configs/experiment.yaml`). Steps 1 to 4 are 1,190 of them. The first plan had 850. On 27 December, we added the split agent with all four labels (340 runs), and step 8.

- [x] 9.1 Check the runs from last night and read 5 logs. You can stop and start the program safely, because it skips finished runs.
- [x] 9.2 Run `uv run whyfail progress --cases main` every few hours.
- [x] 9.3 The program repeats a failed run once. If runs are still missing at the end, start it again. Report how many failed (`uv run whyfail progress --cases main`).
- [x] 9.4 Look at the luck test (step 7 in the table): 30 hidden-label cases once more with the same text, and once with another neutral sentence, "We do not know the season of period B." `uv run whyfail score --cases main` shows how often the answer stays the same. The label must change more answers than this.
- [x] 9.5 Look at the answers without an LLM: always retrain, the fixed rules and the laws of cricket. `uv run whyfail score --cases main` shows them for all cases.
- [x] 9.6 While the runs continue, write `make_results.py` using the practice runs. Use it with `uv run whyfail make-results --cases main`. It stops if a run is missing.
- [x] 9.7 Copy all data and logs to a second place. Done on 29 December as a zip file in a private online folder, not with a DVC remote: `results/runs`, `data`, `.dvc/cache`, `mlruns` and `mlflow.db`. A new zip of 30 December has all logs too (`imiac_backup_2026-12-30.zip`).
- [x] 9.8 Second test (added on 28 December, after the main results): 41 cases from two new leagues, Big Bash and PSL. The plan is in `journal.md`, written before the runs. `uv run dvc repro` builds the cases.
- [x] 9.9 Run the second test, one window for each LLM: `uv run whyfail run-all --cases new_leagues --llm gemini`, and the same with `--llm local`. These are 246 runs for each LLM.
- [x] 9.10 When all runs are there: `uv run whyfail make-results --cases new_leagues`. Report the numbers separately from the main cases.
- [x] 9.11 The ready-made agent (smolagents) on the 85 main cases (added on 28 December, after the main results). The plan is in `journal.md`. First `uv run whyfail freeze-outside`, then one window for each LLM: `uv run whyfail run-outside --cases main --llm gemini`, and the same with `--llm local`. These are 255 runs for each LLM. You can stop them and start again later.
- [x] 9.12 When all runs are there: `uv run whyfail make-outside-results`. Say in the paper that this comparison was added after the main results.

- **Done when:** `uv run whyfail progress --cases main` shows at least steps 1 and 2 finished for both LLMs.
- **Journal:** start and end times, failed runs, how stable the answers are.
- **Commit:** `git commit -m "Add results code"`

---

### Day 10: Results, tables and figures (90% to 100%)

**Goal:** everything the paper needs.

- [x] 10.1 Main table: correct causes and correct fixes, by agent, label and LLM. Only LLM agents, no program without an LLM (`journal.md`, 29 December). Show each true cause separately: "the data broke" is right in 65 of 85 cases, so an agent that always says this looks good in the total. Also show the two questions separately (`domain/scoring.py`): did it see the broken data? Did it say that the game changed?
- [x] 10.2 Question 1: the label effect with a 95% interval (resample whole half-seasons, because up to 4 bug cases use the same matches) and McNemar's test.
- [x] 10.3 Question 2: famous against quiet label, Gemini against the local LLM, and the fact test. Also compare the 48 broken-data cases where the predictions are too low with the 17 where they are too high. A famous season promises higher totals, and this only explains the first group. So if memory causes the trap, the famous label misleads there, and not in the second group.
- [x] 10.4 Question 3: blind-first against normal and "ignore the season".
- [x] 10.5 Wrong answers: did the agent never run the needed check, or did it see the evidence and ignore it?
- [x] 10.6 Report the 10 "both" cases and the season guesses separately. Also show the main results without the 11 bug cases where the final totals moved too (BPL 2024 H2, IPL 2020 H1 and H2). There, "both" is an understandable answer.
- [x] 10.7 Figures as PDF, readable in one IEEE column: error by season, and label effect by agent and LLM.
- [x] 10.8 Add the step `make-results` to `dvc.yaml`. `uv run dvc repro` must rebuild every table and figure from the saved runs.
- [x] 10.9 Write the README. Test it in a fresh copy of the project: `uv sync`, unpack the backup zip (data and logs, see 9.7), `uv run dvc repro`.
- [x] 10.10 Put the IEEE template in `paper/` with section headings only.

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

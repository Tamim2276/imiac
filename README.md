# whyfail

When a prediction model fails, does an LLM agent find the cause in the data, or does it answer from memory?

A model predicts the final total of a T20 cricket innings after 10 overs. In some seasons its predictions become wrong. An agent then has to say why:

- **The game changed.** The model is old and must be trained again.
- **The data broke.** Some records are wrong and must be repaired.
- **Both**, or it is not sure.

Each agent sees the same data with a different season name: hidden, true, a famous wrong season, or a quiet wrong season. If only the name changes the answer, the agent did not use the data alone.

## Results

Right causes with a hidden season:

| Agent | Test | Gemini 3.8 Live | Qwen 3.5 9B (local) |
| --- | --- | --- | --- |
| [smolagents](https://github.com/huggingface/smolagents): writes its own code | 85 main cases | 38 | 23 |
| One prompt: sees all checks at once, no agent | 85 main cases | 63 | 26 |
| Free agent: chooses its own checks | 85 main cases | 60 | 23 |
| Guided agent: gets one small question for each unusual number | 85 main cases | 73 | 73 |
| Free agent | 41 cases from two other leagues | 33 | 15 |
| Guided agent | 41 cases from two other leagues | 40 | 36 |

We made the data faults ourselves, and we chose the checks for these kinds of faults. All tables have 95% intervals: see `results/tables/paper/`. The figures are in `results/figures/paper/`. Decisions, limits and results that we did not expect are in `journal.md`.

## Install

You need Windows, Linux or macOS, [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 and all packages:

```bash
uv sync
```

Everything was tested on Windows 11 only.

## Get the data and the logs

The data and the logs of the agents are too large for Git. They are in one backup file (42 MB). Unpack it in the project folder. On Windows, use Git Bash:

```bash
unzip /path/to/backup.zip
```

You cannot use new files from [Cricsheet](https://cricsheet.org) instead. Cricsheet updates its files often, and the program accepts only the exact versions in `configs/data.yaml` and `configs/new_leagues/data.yaml`.

## Build all tables and figures again

```bash
uv run dvc repro
```

This needs no LLM, no key and no graphics card. [DVC](https://dvc.org) runs only the steps whose inputs have changed. To run every step again, which takes a few minutes:

```bash
uv run dvc repro --force
git status results      # no changed file means: the same results
```

| Step | What it makes |
| --- | --- |
| `prepare-data`, `prepare-new-leagues` | clean tables of balls and innings |
| `choose-model`, `drift-test` | the score model, and its error in every season |
| `try-pairs`, `build-cases`, `build-new-cases` | test cases with a known cause |
| `make-labels`, `make-new-labels` | the season name that an agent sees in each run |
| `make-results`, `make-new-results`, `make-outside-results` | all result tables, from the logs |
| `make-paper` | the tables (CSV and LaTeX) and figures of the paper |

## Read what an agent did

```bash
uv run whyfail show-run case_010 --cases main --agent split      # the guided agent
uv run whyfail show-run case_010 --cases main --agent normal     # the free agent
uv run whyfail show-outside case_001 --cases main                # smolagents
```

## Run the agents yourself

New runs can give slightly different answers, because an LLM does not always answer the same.

1. **Local LLM:** install [Ollama](https://ollama.com) and get the model with `ollama pull qwen3.5:9b`. We used Ollama 0.40.26 and a graphics card with 12 GB.
2. **Gemini:** copy `.env.example` to `.env` and put your key there. Never commit `.env`.
3. **smolagents only:** its code runs in a closed box without files or internet. The box needs [Node.js](https://nodejs.org):

   ```bash
   cd tools/python_box
   npm ci --ignore-scripts
   npm run packages
   ```

Then try the 10 practice cases:

```bash
uv run whyfail check-llm --llm local
uv run whyfail run --llm local --agent split
uv run whyfail score
```

`uv run whyfail --help` shows all commands.

## Folders

| Folder | Content |
| --- | --- |
| `configs/` | all settings, and all texts for the LLMs |
| `src/whyfail/domain/` | rules without any tool: causes, measures, faults, statistics |
| `src/whyfail/application/` | the steps of the study and of the agents |
| `src/whyfail/adapters/` | connections to files, LLMs, LangGraph, LightGBM and MLflow |
| `src/whyfail/cli.py` | the commands |
| `tools/python_box/` | the closed box for the code of smolagents |
| `results/` | tables and figures. The logs (`results/runs/`) are in the backup |

Code imports only from the layers below it: `cli` > `adapters` > `application` > `domain`.

## Check the code

```bash
uv run pytest -q
uv run ruff check .
uv run lint-imports
```

The tests with real LLMs do not run by default: `uv run pytest -m real_llm`.

## Data licence

The match data is from [Cricsheet](https://cricsheet.org), under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).

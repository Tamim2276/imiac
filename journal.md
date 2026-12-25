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
| Data | Cricsheet lists 1,243 IPL and 469 BPL matches | cricsheet.org/downloads, 25 Dec 2026 |
| Data licence | Sharing is allowed with credit: Open Data Commons Attribution License for most data, CC BY 4.0 for the XML files | cricsheet.org/licensing |
| Real change | Average IPL first-innings total: 161 runs in 2008, 193 in 2026. One public project, not reviewed. Check it with our own data on Day 2 | github.com/NSA201006/IPL-Score-and-Win-Predictor |
| Matching a bug to a change | Toy data: faster scoring gave an error of 19.3 runs, direction -17.5. Missing balls tuned to match: 19.3 runs, direction -17.4 | `proposal_v2/toy_simulation.py match` |
| Wrong fix looks right | Toy data, bug in every match: after retraining on broken data, the error on that data fell to 12 runs, but it was 20 to 24 on clean data (linear model) | `toy_simulation.py fix` |
| Both problems | Toy data: two problems can cancel out. The alert was 13 runs (normal is 12), and the error rose to 19 after the correct repair | `toy_simulation.py both` |
| Number of cases | 60 bug cases find a label effect of 20 points about 80% of the time; 22 cases only 24%. Assumes the wrong label spoils 25% of cases and helps 5% | `toy_simulation.py size` |
| Local GPU | Arc B580 with Ollama 0.40.25: `qwen2.5:7b` ran 100% on the GPU at about 74 tokens per second | test on 25 Dec 2026 |
| Weak memory | `qwen2.5:7b` did not know the Impact Player rule, and said IPL 2020 and IPL 2009 were played in India (they were in the UAE and South Africa) | test on 25 Dec 2026 |
| Gemini 3.8 Live | Answers only in audio. Supports function calls, but not JSON output or `thinking_level` | aistudio.google.com/docs/models/gemini-3.8-live |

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
| 26 Dec | Run the 10 practice cases on Google's normal text model too | Shows whether a speech model behaves differently. A reviewer may ask |
| 26 Dec | Fact test: wrong label plus one true sentence, local LLM only | The two LLMs differ in more than memory. This changes only what one LLM knows |
| 26 Dec | No fine-tuning in the main study | We would be measuring our own training. It is an extra idea for later |

## 3. Limits to mention in the paper

- One sport, and only a few real changes, which are related to each other.
- The bugs are made by us. Real faults may look different.
- The toy simulation uses invented matches. It shows what can happen, not how often.
- Two LLMs. They differ in size, training and memory, so a difference between them does not prove the reason.
- Gemini 3.8 Live is a speech model, and Google may change it.

## 4. AI help to report

IEEE asks authors to report AI-generated text, figures, images and code in the acknowledgments: which system, which sections, and how much. Grammar help does not have to be reported, but IEEE recommends it. ([IEEE rules](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/))

| Date | What the AI assistant did | Used in the paper? |
| --- | --- | --- |
| 25-26 Dec | Searched for papers, wrote the proposal text and figures, the toy simulation and the build plan | Not yet |

---

## 5. Daily log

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

# Plan for stage 2: does the agent work on faults that it was not built for?

- **Why:** a reviewer can say "you made the tool for your own four faults". This is the largest limit of the study (`journal.md`, Section 3).
- **Time:** 5 days, Friday 1 January to Tuesday 5 January 2027. Wednesday 6 January is a spare day.
- **After that:** no more experiments. Write the paper from 7 to 14 January. **Deadline:** 15 January 2027.

| Day | Date | Work | Stage 2 done | Decision at the end of the day |
| --- | --- | --- | --- | --- |
| 1 | Fri 1 Jan | Finish the second test. New faults and new cases. Start the four old ways on them | 25% | Are there enough new cases? |
| 2 | Sat 2 Jan | The LLM writes its own checks | 50% | Are its checks good enough? |
| 3 | Sun 3 Jan | One prompt with the same checks. Freeze. Run both | 70% | Is everything ready to freeze? |
| 4 | Mon 4 Jan | Open all results. Tables and figures | 90% | What may the paper claim? |
| 5 | Tue 5 Jan | Update the paper package, the PDFs and the backup | 100% | |
| Spare | Wed 6 Jan | Only for problems | | |

---

## 1. The three questions

1. **New faults:** does the guided agent (`split`), exactly as it is, find faults that nobody had in mind when its checks were chosen?
2. **Own checks:** does it work without checks from us, when the LLM writes them?
3. **Questions or checks:** if one prompt gets the same checks, does the guided agent still win?

## 2. Who takes the test

All of them get the same cases, the same alert and a hidden season, on both LLMs.

| Way | Built by us? | New in stage 2? |
| --- | --- | --- |
| smolagents | No | No, frozen |
| One prompt | Yes, no agent | No, frozen |
| Free agent (`normal`) | Yes | No, frozen |
| Guided agent (`split`) | Yes | No, frozen |
| Guided agent with its own checks | Yes | Yes |
| One prompt with the same checks | Yes, no agent | Yes |

## 3. The rules that make it fair

1. **The faults come from papers, not from us.** The list is every error type of Jenga (missing, swapped, scaled, noisy and badly encoded values), on every part of the data that the score model uses (runs, wickets, venue, teams). The names follow "A Catalog of Data Errors". We leave out only what we used before, what makes no sense, and what causes no alert. The journal lists every one that we leave out, with the reason.
2. **Not only faults.** An agent that always says "the data broke" must not win. So the 18 cases with a real change (10 main, 8 second test) count too. The four frozen ways have their answers there already.
3. **Nobody looks early.** The answers on the new cases stay closed until the own checks are frozen on Day 3. The runs may print them in a file, but we do not read or count them.
4. **Own checks see nothing from us.** The LLM gets the columns and their meaning. It never gets our measures, our faults, or an example of a fault. It writes the checks before it sees a case.
5. **Practice cases only** for improving the new texts. Never the new cases.
6. **Expectations first.** We write them in a config and freeze them before the runs.
7. **We report everything**, also if smolagents or one prompt wins.

---

## 4. Day by day

### Day 1: Friday 1 January. New faults and new cases (0% to 25%)

- [x] 1.1 Second test: wait until one prompt and smolagents are finished on both LLMs (492 runs). Qwen needs until about 11:00.
- [x] 1.2 `make-outside-results --cases new_leagues`, with a DVC step. Compare with the expectations in `configs/new_leagues/later_results.yaml`. Write the result in the journal.
- [x] 1.3 Write the list of all new faults with the rule in Section 3, in `configs/new_faults/`. Write it before any case is built.
- [x] 1.4 Program the new faults in a new file, with tests. The frozen files do not change.
- [x] 1.5 Build the cases on normal half-seasons of all four leagues, about 40. The size of a fault copies the alert of a real change, like in the main test. The rules choose the cases, not we.
- [x] 1.6 Check by hand: open one case of every new fault. Is the fault really there? Is the final total still right?
- [x] 1.7 Write what we expect, then freeze the cases and the expectations.
- [x] 1.8 Start the four frozen ways, on Gemini and on Qwen (evening, about 4 hours on Qwen). Do not read the answers.

**Decision:** fewer than 25 cases? Then allow smaller alerts for all faults, with one rule for all, and write it in the journal. Do not choose single cases.

**Commit:** `git commit -m "Add new faults from published lists and their cases"`

### Day 2: Saturday 2 January. The LLM writes its own checks (25% to 50%)

- [x] 2.1 A prompt that asks for rules which right data must always follow. It has only the columns and their meaning.
- [x] 2.2 The LLM writes every rule as one sentence and a small Python function. The function counts how often a match breaks the rule. It runs in the closed box (`tools/python_box`).
- [x] 2.3 A program tests every rule on normal data from before the cases. A rule stays only if normal matches almost never break it. The limit is in the config.
- [x] 2.4 Each LLM writes its own checks once. Save all of them, also the ones that the program threw away, with the reason.
- [x] 2.5 The guided agent uses these checks in the place of ours. All other steps stay the same.
- [x] 2.6 Try it on the practice cases. Improve the texts only here.

With these checks, the agent was weak on the practice cases (Gemini 2 of 10, Qwen 1 of 10). So the writing step changes, before anybody opens the answers on the new faults:

- [x] 2.7 The LLM first sees 3 normal old matches, and it writes its checks in 5 sessions. Every session shows other matches. The agent uses all rules that stay. In each case, it reads only the rules that some match breaks.
- [x] 2.8 Try it with Gemini on the practice and the toy cases.
- [x] 2.9 Gemini writes its real 5 sessions. Qwen does the same, when the GPU is free: `bash tools/run_qwen_checks.sh`.
- [x] 2.10 Compare with the first version on the practice cases. Use the new checks only if they are better.

**Decision:** look at the checks of each LLM.

| What we see | What we do |
| --- | --- |
| At least 5 working rules from both LLMs | Go on |
| Qwen writes too few | Qwen uses the checks that Gemini wrote. The paper says so |
| Both write too few | Stop steps 2 and 3. Report the new faults only |

**Commit:** `git commit -m "Let the LLM write its own checks"`

### Day 3: Sunday 3 January. Same checks for one prompt, freeze, run (50% to 70%)

- [x] 3.1 One prompt gets the results of the same checks, with the same words and the same table.
- [x] 3.2 Try it on the practice cases.
- [x] 3.3 Write what we expect for both new ways.
- [x] 3.4 Freeze: texts, checks, code, settings. Test that a changed file stops the runs.
- [x] 3.5 Run both on the new cases and on the 18 cases with a real change, on both LLMs (Qwen in the evening).
- [x] 3.6 Check that every run is there. Repeat only runs with a technical problem.

**Commit:** `git commit -m "Freeze and run the agents with their own checks"`

### Day 4: Monday 4 January. Results (70% to 90%)

- [x] 4.1 Open all answers for the first time. Tables: right causes for each way, LLM and new fault, and for the 18 cases with a real change.
- [x] 4.2 Compare with 95% intervals (whole half-seasons, like in the main test).
- [x] 4.3 Which faults does nobody find? Which checks did the LLM miss?
- [x] 4.4 Read three logs: one right, one wrong, one of smolagents.
- [x] 4.5 DVC steps for all new tables and figures. MLflow has every run.
- [x] 4.6 Journal: results, also the bad ones, and the changed limit in Section 3.

**Decision: what may the paper claim?**

| Result | Claim |
| --- | --- |
| Own checks find most new faults, clearly more than the others | It works without checks from us |
| They find about half | Better than the others, but not for every fault |
| The locked agent and its own checks both fail | A guided agent needs good checks from people. This is a finding too |
| smolagents wins on new faults | Free code is better for unknown faults, and fixed checks for known ones |

**Commit:** `git commit -m "Add results on new faults"`

### Day 5: Tuesday 5 January. Package and backup (90% to 100%)

- [x] 5.1 Update the paper tables and figures, the Overleaf project and both guides.
- [x] 5.2 Update the Banglish PDF for the supervisor.
- [x] 5.3 Make the new zip for the writer. Say clearly which numbers are new.
- [ ] 5.4 Backup zip with data and logs (made on 2 January), then upload it (not done yet).
- [x] 5.5 Full check: tests, `ruff`, `lint-imports`, `dvc status`.

**Commit:** `git commit -m "Update the paper package with stage 2"`

---

## 5. How long the runs take

The seconds for one run come from our earlier runs. The two new ways are a guess until Day 2.

| | Runs for each LLM | Gemini | Qwen |
| --- | --- | --- | --- |
| Second test: one prompt, smolagents | 246 | 1 hour | 10 hours |
| Four frozen ways, 40 new cases | 160 | 30 minutes | 4 hours |
| Two new ways, 40 new cases and 18 real changes | 116 | 15 minutes | 1 to 2 hours |

The PC needs to be free for Qwen on the nights of 1 and 3 January.

## 6. What the writer can do now

- **Now:** Introduction, Related Work, Method for the data, the cases and the four ways.
- **Wait until 5 January:** Results, Limitations, Abstract, Conclusion.
- **New papers to cite:** Jenga (EDBT 2021), A Catalog of Data Errors (arXiv 2604.09277), VerifyMAS (arXiv 2605.17467, tests on held-out failure types), Auto-Validate-by-History (checks learned from normal data). Read them before citing.

## 7. If you fall behind

Cut in this order:

1. One prompt with the same checks (3.1). Then the paper cannot say if the questions or the checks help.
2. Qwen for the two new ways.
3. Own checks completely. Then report the new faults with the four frozen ways.

**Never cut:** the new faults with all four frozen ways, the 18 cases with a real change, and the freeze.

On 6 January all experiments stop, finished or not.

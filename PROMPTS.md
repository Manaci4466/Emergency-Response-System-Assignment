# LLM prompt log: Assignment 2

Log every prompt that shaped the design, the code or the report, right after you send it. Each entry
records what you asked, what came back, what you did with it (accepted / modified / rejected, and
why) and **how you checked it**. Assignment 2 asks for that last point explicitly (section 7.3).

The disclosure page needs Prompt 1 **exactly as sent**, typos included, so don't edit it.
The Assignment 1 log is archived in `docs/a1/PROMPTS_a1.md`.

## Tools and models

| Tool | Model / version | Used for |
|---|---|---|
| Claude chat (claude.ai) | Claude Opus 5.5 (the model shown in the chat) | Planning, data checks, the build plan doc, these v2 files, reviewing each phase, report feedback |
| Claude Code in PyCharm (Claude subscription) | Claude Opus 5.5 | Implementing the phases in the repo, running tests and scripts |
| Report polishing | Claude Opus 5.5  | Language and clarity only; every revision checked for new claims |

## How I checked LLM output (summary for the disclosure page; fill in at the end)

- Code: *(e.g. ran pytest after every phase; read every diff; golden test that the A1 scenarios still give the A1 numbers; brute-force check of the CSP; gradient check of the MLP)*
- Numbers: *(e.g. every number in the report comes from a file in `results/` that I regenerated myself)*
- Explanations: *(e.g. checked against the DL1 / ML1 slides; worked one forward/backward pass by hand)*

---

## Prompt 1: first substantive prompt (2026-12-11 07:00, Claude chat)

> Okay this is the next assignment:
> I need you to make a plan I can use to refactor my code. Also base my operating procedure based on what I did before. So what I mean generate a second CLAUDE.md but version 2, PROMPTS.md but version 2, create README version 2 and at the create a second report version 2. I need you basically to create me a concrete plan to use in Claude Code in Pycharm like before!

Attached: Assignment2.pdf; the course slides 08 Machine Learning 1, 09 Deep Learning 1, 10 MDPs and
11 Reinforcement Learning; the package README, incident_generator.py, demand_process.py, and the
seven city files (city_graph.json, responders.csv, shifts.csv, road_reports.csv,
observed_traffic.csv, road_probabilities.json, traffic_probabilities.json).

**Response:** Claude ran data checks on the new city and on 16 generated days, then ran my
unchanged A1 code on a generated day. Its findings:
- The A1 code handles only 239 of 420 incidents: all 181 two-skill incidents are dropped, because
  `required_capability` is compared as one string.
- 81 assignments start while the responder is off duty.
- The A1 validator still reports 0 errors, because it knows neither rule.
- The hot district rotates per day, so a time-of-day average blurs it.
- A small throwaway MLP sketch beat the time-of-day and persistence baselines on next-hour demand.

It recommended deep learning (an MLP demand forecaster that decides where idle responders wait)
over RL, given the time left. It then wrote a build plan doc (time plan, 12 design decisions,
Phases 0–8 with paste-ready prompts, a defence drill, scope cuts) and these four v2 files.

**What I did:** *(fill in: e.g. accepted DL; accepted / changed decisions D1–D12 — note any change and why)*

**How I checked it:** *(fill in: e.g. reran the A1 code on data/Quickstart/Scenario1 myself and got the same 239/420; read demand_process.py to understand the data, without using it as a model input)*

---

## Prompt 2: Phase 0 kick-off (2026-12-11, Claude Code in PyCharm)

> Phase 0 (kick-off, no code). Read CLAUDE.md, README.md (it describes the TARGET state, not the current code), generator/README.md and the current src/ and tests/.
> 1. Summarise in at most 10 lines what has to change from Assignment 1 and in which modules.
> 2. List decisions D1-D12 in one line each and tell me which ones you think are risky or unclear, with a reason.
> 3. Run pytest and report the result.
> 4. Run python run.py data/Quickstart/Scenario1 with the UNCHANGED A1 code and report handled, deadlines met and validator output (this is the "before" number for my report).
> Do not change any file.

**Response:** Claude summarised the changes per module: the loader and a new `duty.py`; team
allocation; a tick loop with incident releases; validator and statistics v2; the new forecaster
modules; `run.py`. Bayes, HMM, cost model and A\* stay unchanged. It flagged these
decisions as risky or unclear:
- D3: response time ranks before team size, so a two-unit team that arrives 1 s earlier beats one
  unit, which wastes scarce skills.
- D10: queueing a dispatch behind a move can add up to 900 s to a response, so repositioning could do
  worse than `none`.
- D1: when does the busy period of the first member to arrive start?
- D4: what "start" means for queued jobs.
- D5: what if overtime runs into the next shift?
- D6: the cost of retrying every tick, and the effect on the A1 golden results.
- D11: 10 evaluation days is a small sample, so compare per day.

Results: pytest 110 passed, 1 skipped. The unchanged A1 code on `data/Quickstart/Scenario1`
handled 239/420 (all 181 two-skill incidents unhandled), met 55.0% of deadlines, and its validator
reported 0 errors and 189 warnings (181 unhandled + 8 late). 81 of the 239 assignments start while
the responder is off duty. No files were changed.

**What I did:** accepted the review. The numbers are my "before" baseline (`results/a1_before.txt`,
Prompt 3). I acted on the D1, D3, D4, D5, D6, D9 and D10 points in Prompt 3.

**How I checked it:** the run's statistics.txt and validator line match the known values in
CLAUDE.md (239/420, 0 errors). Claude counted the dropped two-skill incidents (181, all of them) and
the off-duty starts (81) with a separate script that reads plan.json and shifts.csv directly.

---

## Prompt 3: decision changes after the kick-off review (2026-12-11 08:10, Claude Code in PyCharm)

> Your Phase 0 review was good. Update CLAUDE.md (section Design decisions) as follows, show me the diff, then stop.
> - D1: add "A member is busy from its own start until the team's finish, including any wait on scene. Response time is per incident: team arrival - timestamp."
> - D3: the objective becomes (priority-weighted late, total team size, total response time): never send two units when one arrives on time.
> - D4: add "Start = departure time, also for queued jobs: max(now, free_at) must lie inside a shift."
> - D5: add "Every gap between shifts in this roster is 7200 s; the longest expected base-to-node trip is 1131 s and the longest time_required is 2394 s, so a job cannot run into the next shift. Assert this instead of handling it."
> - D6: add "Run the CSP only when the pending pool is not empty AND something changed since the last attempt (a new release, a responder became free, a shift started). All A1 incidents were handled, so retrying cannot change the golden results."
> - D9: add "Mean travel time FROM the waiting node to the other nodes of its district, on directed roads."
> - D10: replace the queueing sentence with "A move can be interrupted: a unit dispatched during a move starts from the next node on its move path, at the time it reaches that node; moves.json records the shortened move."
> Also write your point-4 numbers to results/a1_before.txt exactly as you printed them, with no interpretation.
>
> Do not forget to log my prompts for me. With everything you and I did.
>
> In PROMPTS.md, log the kick-off review as a prompt entry, then this one with "accepted D3 and D10 changes, because…". It's a concrete example of a suggestion I changed, which the disclosure page asks for.

**Response:** Claude made the seven edits to the design decisions in CLAUDE.md and showed the diff.
It also wrote `results/a1_before.txt` (the four numbers, without the explanations) and logged
Prompts 2 and 3.

Before writing D5, Claude checked my numbers with a script, and two of them were not the bound that
matters:
- After a job a responder stands at an incident, not at its base. The longest trip that can start a
  job is therefore the longest node-to-node trip, 1350 s, not 1131 s from a base.
- 2394 s is the longest time_required in the first 16 days. Over all 130 generated days it is
  2400 s.

The conclusion still holds (1350 + 2400 = 3750 < 7200), so D5 states the corrected numbers.

**What I did:** accepted the D3 and D10 changes, because the review showed that the original
versions worked against the goal:
- **D3** put total response time before team size. A two-unit team that arrives one second earlier
  would then beat a single unit that is also on time. Every generated incident can be covered by
  one on-duty responder, and some skills (CPR, Life support, …) have only two holders on duty at
  times. So the second unit is wasted on this incident and missing for the next one.
- **D10** queued a dispatch behind a move. A move can take up to 900 s, so repositioning could
  delay a response by up to 900 s and do worse than not repositioning at all. Interrupting the move
  at its next node bounds the extra delay to one road.

I wrote D1, D4, D6 and D9 myself, to make the points the review called unclear precise. I accepted
Claude's correction of my D5 numbers.

**How I checked it:**
- Read the CLAUDE.md diff.
- The 7200 s shift gaps, the 1131 s and 1350 s trips and the 2400 s time_required come from scripts
  run in this session on `generator/city/shifts.csv`, the A1 cost model with A\*, and all 130
  generated days.
- "All A1 incidents were handled": the committed `results/{small,medium,large}-csp/statistics.txt`
  report 7/7, 12/12 and 20/20 handled.

---

<!-- One entry per phase prompt (Phases 1-8), plus every follow-up that changed something:
     a bug you asked it to fix, a suggestion you rejected, a question about a concept.
     The report's Part 2 and the disclosure page need at least one case where YOU corrected
     or rejected LLM output, with the evidence. Log those the moment they happen.

## Prompt N: <topic> (<date time>, <tool>)

> <exact prompt>

**Response:** <1-2 lines>
**What I did:** accepted / modified / rejected, because ...
**How I checked it:** <test, hand calculation, rerun, reading the code, comparing with the slides>
-->

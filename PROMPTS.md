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

## Prompt 4: D5 rule + Phase 1, loader v2 and duty (2026-12-11, Claude Code in PyCharm)

> First, in CLAUDE.md D5, replace "Assert this instead of handling it." with: "A responder may only join a team whose finish is before that responder's next shift start. For a single responder this always holds (1350 + 2400 < 7200); it can only bind when a teammate's queue delays the team. Phase 2 implements it as part of the dispatch option."
>
> Phase 1 (data_loader v2 + duty). Follow CLAUDE.md. Before coding, explain the change in at most 5 lines.
> 1. Incident keeps required_capability (raw string, used in output) and gets required_skills: frozenset[str] (split on ';', stripped).
> 2. Optional shifts.csv -> per responder a sorted tuple of (start, end) intervals, [start, end) in seconds. Validate: start < end, known responder id, no overlapping intervals per responder; clear ValueError otherwise. No shifts.csv (A1 scenarios) -> every responder on duty [0, inf). shifts.csv present but a responder has no rows -> never on duty, with a warning.
> 3. Split loading in load_city(folder) (everything except incidents.csv; needed for generator runs) and load_scenario(folder) = city + incidents.
> 4. New src/duty.py with pure functions: on_duty(shifts, rid, t), shift_containing(shifts, rid, t) -> (start, end) | None, next_shift_start(shifts, rid, t) -> float | None.
> 5. Tests: A2 city counts (150 nodes, 558 roads, 30 responders, 70 shift rows); on_duty at shift_start is True and at shift_end is False; R4 is on duty at t=0, off at 3600, on again at 10800; 'First aid;Rescue' -> {'First aid', 'Rescue'}; malformed shifts (end <= start, unknown id, overlap) raise ValueError; A1 loader counts unchanged.
> End with: pytest output, a 5-line summary (which modules changed and how), and 2-3 report sentences marked SUGGESTION.

**Response:**
- **D5 in CLAUDE.md:** changed as asked.
- **Loader:** `Incident.required_skills` is computed in `__post_init__`, so the A1 tests that build
  incidents positionally did not change. `Scenario.shifts` defaults to [0, inf) for everyone when there
  is no `shifts.csv`. New `load_shifts` (validated) and `load_city`; `load_scenario` = `load_city` +
  incidents.
- **New `src/duty.py`:** `on_duty`, `shift_containing` (bisect), and `next_shift_start` (strictly
  after t).
- **Tests:** added to `tests/test_data_loader.py` and a new `tests/test_duty.py`.
- **Mutation sweep fix:** the opt-in sweep failed on the unmutated code because its temporary copy
  lacked `generator/`, which the new tests read. Claude added `generator` to the copy list in
  `tools/mutation_sweep.py`; no test changed.

**What I did:** I changed my own D5 decision from "assert it cannot happen" to a real constraint. The
assertion only holds for a single responder: in a team, one member can wait on scene for a queued
teammate, so the team's finish can move past that member's next shift start.

**How I checked it:**
- pytest: 125 passed, 1 skipped. The mutation sweep (RUN_MUTATION_SWEEP=1) still catches 35/35
  mutants.
- small, medium and large give byte-identical plan.json and statistics.txt to the committed
  `results/*-csp/`.
- The unchanged allocation still gives 239/420 on `data/Quickstart/Scenario1`.
- Differential test: the bisect-based `on_duty` equals a plain scan of the shifts for every responder,
  every 60 s of the day.

---

## Prompt 5: Phase 1 sentence into the report (2026-12-11, Claude Code in PyCharm)

> add the suggestion in the report as I said and like I said make it short.

**Response:** Claude added a shortened version of the Phase 1 SUGGESTION to section 1 of `report.md`
(2 sentences, about 50 words), under the heading **Skills and shifts.**
**What I did:** accepted; it is shorter than the suggestion.
**How I checked it:** read it against the code: `Incident.required_skills`, `load_shifts`, the
default [0, inf) in `Scenario`, and the identical A1 outputs from Prompt 4.

---

## Prompt 6: Phase 2, multi-skill teams and duty in allocation (2026-12-11, Claude Code in PyCharm)

> Phase 2 (multi-skill teams + duty in allocation). Follow CLAUDE.md, decisions D1-D5 and D8. Explain the plan in at most 5 lines first.
> 1. Route cache: edge costs are static for the whole simulation, so create ONE RouteCache per simulation (A* results keyed by (from, to)) instead of one per round. Test: cached result == fresh A* on 200 random node pairs of the A2 city.
> 2. One function computes a responder's dispatch option for an incident at time now: start = max(now, free_at); allowed only if start lies inside an on-duty interval (D4); location at start = its base if start is in a later shift than its last activity (D5), else its current location; arrival = start + route time. CSP and greedy both use it.
> 3. Teams (D1, D2): for required skills K, candidate teams = minimal covers of K by responders with a valid option, size <= |K|; a member that adds no new skill is not allowed. Team arrival = max member arrival; late iff team arrival > deadline; all members are busy until finish = team arrival + time_required and are then at the incident. Each member gets its own Assignment (own path, own start) with the shared incident_id. A responder may only join a team whose finish is before its next shift start (D5).
> 4. CSP: variables = the round's incidents, values = teams; keep backtracking, MRV (fewest on-time teams), forward checking and branch and bound; objective (weighted late, total team size, total response time), lexicographic (D3). In a comment, explain why the A1 lower bound is still valid with teams.
> 5. Greedy baseline: incidents in id order, each takes the team with the earliest team arrival (ties: smaller team, then ids).
> 6. Tests: (a) A1 scenarios give exactly the A1 results (small 28.6% / weighted missed 24, medium 91.7% / 4, large 65.0% / 36); (b) CSP == brute force over all team combinations on 20 random small rounds (<= 3 incidents, <= 6 responders, multi-skill) on the A2 city; (c) a two-skill incident with no single coverer gets a 2-member team whose arrival is the later member's; (d) an off-duty responder is never chosen, a job starting 1 s before shift end is allowed and overruns; (e) after a shift change the responder starts from its base; (f) no team contains a member that adds no skill; (g) a responder whose next shift starts before the team's finish is never in that team.
> End with: pytest output, the allocate() runtime on a 3-incident round, a 5-line summary, SUGGESTION sentences.

**Response:** Claude rewrote `src/allocation.py`:
- a `RouteCache` shared by every round of one simulation;
- one dispatch-option function (`_Planner.option`) used by both the CSP and greedy;
- `minimal_covers`, and `Team` (arrival = the latest member's, the D5 check);
- the CSP over teams with the objective (late, size, response);
- greedy over teams.

The simulator creates one `RouteCache`. All seven A1 golden outputs (`results/*-csp`, `*-greedy`) are
byte-identical.

Test (b) failed on 5 of 20 random rounds. Claude found that all 5 share a responder between two
incidents. A scratch CSP that branches over every incident order matched the brute force on 20/20.
So the cause is the A1 limitation already documented in allocation.py: MRV fixes the job order of
a shared responder. Branching over all orders kept the A1 headline numbers but needed 10–50× more
nodes, and it would make MRV irrelevant to the answer, which breaks the A1 "no MRV" mutant and the
A1 report claim. Claude asked me which option to take.

**What I did:** I chose to keep MRV and make test (b) honest:
- CSP == brute force on rounds without a shared responder (12/20; 5 of those have ≥ 2 incidents and
  8 have a two-skill incident);
- CSP ≥ brute force on the other rounds.

A second difference was only bookkeeping: the brute force charged for incidents that had no team at
the start of the round, which `allocate` reports as unhandled. The brute force now leaves them out,
like `allocate`. Three mutants in `tools/mutation_sweep.py` point at the rewritten lines, with the
same bugs.

**How I checked it:**
- pytest: 152 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- The brute force is independent: it uses plain scans of the shifts, its own minimal-cover check and
  direct A\*.
- The A1 golden runs are byte-identical.
- allocate() on 3-incident rounds (30 responders, warm cache): median 2.2 ms, max 60.5 ms.
- `run.py` on the generated day now stops in `compute_statistics` ("an incident was assigned more
  than once"), because teams give two plan entries per incident. Statistics v2 is Phase 3.

---

## Prompt 7: Phase 2 sentences into the report (2026-12-11, Claude Code in PyCharm)

> add the suggestion in the report and keep it short

**Response:** Claude added a shortened version of the Phase 2 SUGGESTION to section 1 of `report.md`
(3 sentences), under the heading **Teams.**
**What I did:** accepted.
**How I checked it:** read it against `minimal_covers`, `Team`, the CSP objective and the
lower-bound comment in `src/allocation.py`.

---

## Prompt 8: commit Phase 2, test (b) gap report, Phase 3 releases and simulator v2 (2026-12-11, Claude Code in PyCharm)

> commit phase 2
> Before Phase 3: for test (b), report for the 8 shared-responder rounds how many are equal to the brute force and how many are worse, and by how much (late weight and seconds). Keep the assertion that plans are valid, but say in a comment that CSP >= brute force holds by construction. In Phase 3's statistics, also count per day the allocation rounds with at least 2 incidents, and the rounds where two incidents share a responder, so I can report how often this limitation can matter.
>
> Phase 3 (incident releases + simulator v2 + statistics v2 + run.py). Follow CLAUDE.md, D6-D8. Explain the plan in at most 5 lines first.
> 1. src/incident_source.py: an IncidentSource protocol with release_until(t) -> list[Incident]. CsvReplay applies exactly the generator's rule (timestamp <= t, each incident once, t non-decreasing, else ValueError). GeneratorSource(seed, split, day, demand_scale) wraps generator/incident_generator.IncidentGenerator; do NOT edit the provided files (put generator/ on sys.path inside this module, because incident_generator imports demand_process by absolute name).
> 2. Simulator: t = 0, tick, 2*tick, ... 43200 (tick default 1 s). Each step: released incidents join a pending pool; if the pool is not empty, run ONE allocation round over all pending incidents with the current responder states; assigned incidents leave the pool, the rest are retried next step; every reposition_interval seconds call a reposition hook (policy 'none' does nothing until Phase 6). The planner sees only released incidents, current states and public data.
> 3. Statistics v2 per day: the A1 statistics (same definitions) + deadlines met for one- vs two-skill incidents + per priority + unhandled at end of day + total overtime (s) + team-size counts + number of moves and total move time (0 for now).
> 4. run.py: 'python run.py <scenario folder>' (CSV replay, as in A1) or 'python run.py --generate --seed 42 --split training --day 0' (city from generator/city). Options --policy csp|greedy, --tick, --reposition none, --out. Writes plan.json (same four keys, one entry per team member), moves.json ([] for now) and statistics.txt, then runs the validator.
> 5. Tests: (a) CsvReplay of data/Quickstart/Scenario1 and GeneratorSource(42, training, 0) release the same incidents and give the same plan; (b) no clairvoyance: in a copy of the day, change every incident with timestamp > T; all assignments that start <= T stay identical; (c) an incident whose skill has no on-duty holder stays pending and is assigned when a holder's shift starts; (d) the A1 scenario results are unchanged.
> End with: pytest output, run.py console output for the Quickstart folder and for --generate, the runtime of one 12-hour day (target < 10 s; if slower, profile and tell me before optimising), a 5-line summary, SUGGESTION sentences.

**Response:**
- **Phase 2 commit:** on branch `phase-2-teams`, merged into main with `--no-ff` (not pushed).
- **Test (b), 8 shared-responder rounds:**
  - equal to the brute force on 3;
  - worse on 5: +4 late weight / +3611 s, 0 / +2461 s, +4 / −1517 s, 0 / +864 s and +8 / +2878 s;
  - team sizes always equal.

  The gaps are now asserted. A comment says CSP ≥ brute force holds by construction. Every plan is
  checked for validity (skills covered, duty, D5, team timing).
- **Claude corrected its Phase 2 report.** Test (a), the A1 golden results, had only been checked by
  diffing by hand; no pytest test covered it. It is now a real test: all six committed A1 result
  folders are byte-identical.
- **Phase 3 code:**
  - `src/incident_source.py` (CsvReplay, GeneratorSource);
  - a tick-loop simulator with a pending pool that retries only on a change (D6);
  - `RoundStats.shared_responder`;
  - statistics v2: team arrivals, a `DayStatistics` block that A1 folders don't print, and rounds
    with ≥ 2 incidents or a shared responder;
  - `run.py --generate` and `moves.json`.
- **Mutation sweep:** the clairvoyance mutant now targets the release rule, and `results/` was added
  to the sweep's copy list.

**What I did:** accepted. *(fill in anything you change after reading it)*

**How I checked it:**
- pytest: 166 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- The CSV replay and the generator release the same 420 incidents at the same seconds and give a
  byte-identical plan.json.
- One day runs in 0.65 s.
- Quickstart: 414/420 handled, deadlines met 39.5% (A1 "before": 55.0%, with 81 off-duty starts),
  456 allocation rounds, 138 with ≥ 2 incidents, 4 with a shared responder.
- The validator still reports 249 errors (capability 176, duplicate 24, path_start 49), because it
  does not know teams, skill sets or D5 yet. That is Phase 4.

---

## Prompt 9: Phase 3 sentences into the report (2026-12-11, Claude Code in PyCharm)

> add the suggestion in the report and keep it short

**Response:** Claude added a shortened version of the Phase 3 SUGGESTION to section 1 of `report.md`
(2 sentences), under the heading **Releases.**
**What I did:** accepted.
**How I checked it:** read it against `src/simulator.py` and `src/incident_source.py`. "4 of 456
rounds" comes from the Assignment 2 block of statistics.txt for `data/Quickstart/Scenario1`.

---

## Prompt 10: Phase 3 diagnostics before committing (2026-12-11, Claude Code in PyCharm)

> Phase 3 diagnostics before committing. Write scripts in tools/ and outputs in results/diagnostics/. Do not change the planner. Use ONLY training days from data/Scenarios (splits.csv), never data/Evaluation.
> 1. D3 check. Lateness in the objective is a weighted COUNT, so when every option is late, team size (2nd key) beats response time: a single responder queued an hour away wins over a pair that is late by one minute. On the first 5 training days compare: (A) current (late, team size, response time); (B) A1 order (late, response time, team size); (C) (late, response time + 300 s per extra member); (D) the same with 900 s. Per variant report: deadlines met %, 1-skill and 2-skill on time %, Critical on time %, average response time, team-size counts, and for 'Medical emergency;Rescue' how many went to R5/R10 alone vs to pairs.
> 2. Attribution on data/Quickstart/Scenario1: (i) full A2 rules, (ii) shifts ignored (everyone always on duty), (iii) two-skill incidents removed, (iv) both. Report on-time % of the single-skill incidents and average response for each.
> 3. Idle capacity: every 300 s count, per vehicle type, the responders that are on duty with nothing committed (free_at <= t). Report the mean per vehicle type over the day and per 2-hour block, on the same 5 training days, for variant (A) and the best variant from 1.
> Print the tables; no interpretation in files. Then stop.

**Response:** Claude wrote `tools/diagnostics_phase3.py`, which writes three files in
`results/diagnostics/`: `d3_objective.md`, `attribution.md` and `idle_capacity.md`. The planner was
not changed:
- The variants are a patched copy of the `allocation.py` source, executed as a separate module.
  Three exact replacements are asserted.
- Idle capacity is read through the reposition hook, which returns the states unchanged.

Results (5 training days, pooled), deadlines met: A 48.2%, B 36.6%, C 39.1%, D 44.6%. A is
highest on every day. Attribution on Quickstart, single-skill incidents on time: full 53.1%, shifts
ignored 82.8%, two-skill incidents removed 89.1%, both 96.7%. Idle capacity (variant A, mean over the
day): Ambulance 1.68, FireTruck 1.28, PoliceUnit 3.87.

**What I did:** Kept D3, because it gave the most deadlines met on every one of 5 training days (48.2% vs 36.6% for the A1 order); my LLM's hypothesis that D3 hurt was tested and rejected. Attribution: shifts and two-skill demand both cause the drop. Few idle units means repositioning can only have a small effect.

**How I checked it:**
- Variant A on Scenario1 gives 39.5%, the same as the real planner (Prompt 8).
- Attribution (iv) gives 96.7% and 278.1 s, the same as the unchanged A1 code on the same incidents
  (`results/a1_before.txt`: 231/239 on time, 278.1 s).

---

## Prompt 11: keep the disclosure page up to date (2026-12-11, Claude Code in PyCharm)

> Before we move on, Throughout this process do not forget to write to the lLM disclosure page about the decisions I reversed and changed and all that. This is just for your information

**Response:** Claude added a short list to the LLM disclosure section of `report.md`. It covers the
D3/D10 changes, the D5 correction and constraint, the MRV-versus-brute-force choice, and the golden
test the LLM had wrongly reported as done. Claude will update the list after every such prompt.
**What I did:** accepted.
**How I checked it:** compared each line with Prompts 3, 4, 6 and 8 above.

---

## Prompt 12: D5 check + Phase 4, validator v2 and baseline freeze (2026-12-11, Claude Code in PyCharm)

> Also check D5: every member's finish (team arrival + time_required) is before its next shift start, and all members of one incident share the same team arrival.
>
> Phase 4 (validator v2 + baseline freeze). Follow CLAUDE.md. Explain the plan in at most 5 lines first.
> 1. Extend src/validator.py WITHOUT importing allocation, simulator or duty (re-implement the duty check in a few lines; it may use data_loader and cost_model). Checks: four-key schema; per incident the union of member capabilities covers required_skills; each member is on duty at its start; start >= incident timestamp; no responder has overlapping activities (jobs, and moves from moves.json); every path is a chain of usable roads that starts where the responder is at that moment (base at its first shift or at the start of a later shift, otherwise the last incident or move destination); arrival = start + path time; work starts at the team's last arrival; finish = that + time_required; statistics recomputed and compared with statistics.txt.
> 2. Fault-injection tests, one per rule, each giving exactly the expected error code: skill not covered, off-duty start, start before timestamp, overlap, wrong path start after a shift change, wrong path start after a move, broken path, statistics mismatch.
> 3. Baseline freeze: run csp with --reposition none on data/Quickstart/Scenario1 and on the 3 A1 scenarios; write results/baseline/<name>/ (plan, moves, statistics) and results/baseline.md (a table written by the script, no conclusions).
> End with: pytest output, validator output on all baseline runs (0 errors required), a 5-line summary, SUGGESTION sentences.

**Response:** Claude rewrote `src/validator.py`. It imports nothing from allocation, simulator, search
or duty; the shift checks are re-implemented as plain scans.
- **Teams and D5:** per-team skill cover; team arrival = the latest member's arrival, recomputed from
  each path; new error codes `off_duty`, `next_shift` (D5) and `move_arrival`.
- **Timeline:** one timeline per responder over jobs and moves, giving the path start (the base after
  a shift change, otherwise the last incident or move end) and the overlap check.
- **Statistics:** recomputed from team arrivals; the Assignment 2 block (skill groups, unhandled,
  overtime, team sizes, moves) is checked too.
- **run.py** passes moves.json to the validator.
- **Tests:**
  - 7 fault injections on the generated day (seed 42, training day 0), each giving exactly its code;
  - a D5 fault (`next_shift`);
  - an A2 statistics mismatch;
  - a real-day test that all members share one team arrival (= the latest member arrival) and finish
    before their next shift.
- **Baseline:** `tools/freeze_baseline.py` writes `results/baseline/` and `results/baseline.md`.
- **Mutation sweep:** three validator mutants re-pointed at the rewritten lines.

**What I did:** accepted.

**How I checked it:**
- pytest: 178 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- The validator gives 0 errors on all four baseline runs.
- The small, medium and large baselines are byte-identical to the committed A1 results.
- The A1 fault-injection tests still give their codes.

---

## Prompt 13: Phase 4 sentences into the report (2026-12-11, Claude Code in PyCharm)

> add the suggestion in the report and keep it short

**Response:** Claude added a shortened version of the Phase 4 SUGGESTION to section 1 of `report.md`
(2 sentences), under the heading **Validator.**, citing results/baseline.md.
**What I did:** accepted.
**How I checked it:** read it against `src/validator.py`, the fault table from
`tests/test_validator.py`, and results/baseline.md (39.5%, 0 errors).

---

## Prompt 14: Phase 5, deep-learning demand forecaster (2026-12-11, Claude Code in PyCharm)

> Phase 5 (deep learning: demand forecaster). Follow CLAUDE.md, D9-D12 and the no-leakage rules. Explain the plan in at most 5 lines first, linked to the DL1 slides (perceptron, MLP, ReLU, quadratic loss, backprop, gradient descent, early stopping).
> 1. src/districts.py: 6 districts = a 3 x 2 grid over the city's bounding box; waiting node per district = the node with the lowest mean expected travel time to the other nodes of its district (A1 cost model, tau 0.5). Vehicle-type demand: map every skill to the vehicle type that holds it most often in responders.csv; an incident adds 1 for each distinct vehicle type among its skills. Print the mapping and the 6 waiting nodes; test 25 nodes per district.
> 2. src/features.py: features(released, t) uses ONLY incidents with timestamp <= t: counts per (district, vehicle type) in [t-15m,t), [t-30m,t), [t-60m,t), [t-120m,t) = 72 values, plus sin/cos of the time of day and a one-hot of the 2-hour clock block = 80 values. target(day, t) = counts per (district, vehicle type) in [t, t+60m) = 18 values. One sample every 300 s for t in [1800, 39600]. Test: adding an incident with timestamp > t never changes features(t).
> 3. src/mlp.py, numpy only, written by hand: 80 -> H (ReLU) -> 18 (linear); loss = 0.5 * mean squared error; backpropagation as on the DL1 slides; mini-batch gradient descent (batch 64); He initialisation; fixed seed. Tests: gradients match finite differences (relative error < 1e-5) on a tiny network; a toy linear target is learned to near-zero loss.
> 4. src/train_forecaster.py: datasets from data/Scenarios, split by splits.csv (whole days); standardise with mean/std of the TRAINING samples only; early stopping on validation loss (patience 20, keep the best weights); grid H in {16, 32, 64} x learning rate in {0.01, 0.003}, chosen on validation loss only. Save models/forecaster.json (weights, scaler, feature config, chosen H and learning rate, seed, training and validation day names, best epoch) and results/forecast_training.csv (epoch, train loss, validation loss for the chosen setting).
> 5. src/forecasters.py: one interface predict(released, t) -> 18 values, for: tod (mean target per clock time over training days), persistence (counts of the last 60 min), linear (same trainer, no hidden layer), mlp (loads models/forecaster.json read-only).
> 6. A script writes results/forecast_eval.md: MSE and hottest-district hit rate (per vehicle type) on the validation days for all four forecasters.
> End with: pytest output, chosen H, learning rate and best epoch, the forecast_eval table as written, a 5-line summary, SUGGESTION sentences. Give me the numbers; I write the interpretation.

**Response:**
- **New modules:**
  - `src/districts.py`: row-major numbering, checked against the known bases;
  - `src/features.py`;
  - `src/mlp.py`: hand-written forward pass, backprop, mini-batch gradient descent, early stopping;
  - `src/train_forecaster.py`;
  - `src/forecasters.py`: tod, persistence, linear, mlp.
- **Evaluation script:** `tools/forecast_eval.py`.
- **Training:** seed 2026, 12192 training and 3048 validation samples. The grid chose H = 64,
  learning rate 0.01, best epoch 365 (stopped at 385), validation loss 1.9516. Two settings (H 16
  and 32 at lr 0.003) reached the 1000-epoch cap without stopping early.
- **Validation days, MSE:** tod 19.40, persistence 23.95, linear 9.13, mlp 3.90.
- **Validation days, hottest-district hit rate (mean):** 18.8%, 50.2%, 70.6%, 85.1%.
- **Waiting nodes:** N33, N52, F3, F1, F2, N119.
- **Mutation sweep:** `models/` was added to its copy list.

**What I did:** *(fill in: your interpretation and any change)*

**How I checked it:**
- pytest: 196 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- Backprop matches central finite differences (relative error < 1e-5) for the MLP and the linear
  model.
- The saved scaler equals the mean and std of the 96 training days (recomputed in a test).
- The training and validation day lists are disjoint.
- The MLP's MSE (3.9032) is twice its validation loss (1.9516), as expected for 0.5 · MSE.
- Two of Claude's own test expectations were wrong at first and were caught by the run: a
  hand-counted feature window, and the toy MLP still improving at 600 epochs. Only the tests were
  corrected.

---

## Prompt 15: Part 1 in my own words + disclosure fixes (2026-12-11, Claude Code in PyCharm)

> fix my report to match this but make sure to keep it under the 2-3 page limit: *(pasted review from Claude chat: Part 1 is almost word for word Claude Code's SUGGESTION sentences, so rewrite it in my own words; a table of facts per point (before, unchanged, changes, why the drop, D3 evidence, D4/D5, tests); fix the D3 and D5 disclosure items; add the attribution item)*

**Response:** Claude Code did NOT write the Part 1 prose, because the review asks for my own words.
It removed the four SUGGESTION paragraphs. In their place it added:
- the factual components table;
- under each Part 1 heading, a comment with the fact, its file, and a question for me to answer.

It corrected the disclosure list:
- D3: the real reason, plus the 4-objective check;
- D5: who said what (Claude chat vs Claude Code);
- a new item: the off-duty explanation of the score drop versus my attribution run.

**What I did:** *(fill in: my rough sentences per heading, then Claude chat tightens them)*
**How I checked it:** every fact in the comments matches its file: `results/a1_before.txt`,
`results/diagnostics/*.md`, `results/baseline/Scenario1/statistics.txt` and the test output.

---

## Prompt 16: my Part 1 answers, corrected and put in the report (2026-12-11, Claude Code in PyCharm)

> Before: My code before did not support two-skill incidents. The validator before was based on the plan code.
> What stayed the same: the road and traffic models can stay the same because it is not that the traffic model and road are changed. It is the responder capibilities, shifts and one city and generated incidents.
> Teams and D3: It takes capacity when one responder already arrives on time
> Shifts: because it can be of use for very incident-heavy moments.
> Why the score dropped: that the system is becoming more efficiënt!
> The pending pool keeps all teams or responders that are busy
> Fix my answers and understand the goal is not for me to perfectly understand but to understand enough. So correct and refine my answers and put them in the report!

**Response:** Claude Code corrected three answers, with the reason for each:
- The old validator was independent of the planner, but it only knew the A1 rules.
- The score dropped because the A2 rules are stricter (shifts, two-skill work), not because the
  system got more efficient. Evidence: the attribution run returns exactly to 96.7% when both are
  undone.
- The pending pool holds released incidents that are not yet assigned, not responders.

It also made the overtime reason precise: without overtime, nobody could start a job near the end of
a shift. It then wrote Part 1 from my answers and the files, adding no new claims, plus a Releases
and a Tests paragraph built from the facts, and added an item to the disclosure list.
**What I did:** accepted the corrections; *(re-read Part 1 and check that I can explain each sentence)*
**How I checked it:** every number in Part 1 matches its file in brackets.

---

## Prompt 17: CLAUDE.md known value + linear policy in Phases 6–7 (2026-12-11, Claude Code in PyCharm)

> Two small changes, then Phase 6:
> 1. In CLAUDE.md "Known values", replace the exploratory-forecast bullet with: "The 12-day exploratory sketch overfitted after about 50 epochs; with 96 training days the best epochs were 365-1000 (results/forecast_training.csv, Phase 5 grid)."
> 2. In Phase 6 and Phase 7, also include the 'linear' forecaster as a repositioning policy, so the evaluation has four forecasts of increasing quality (tod, persistence, linear, mlp). Then I can check whether a better forecast gives a better plan.

**Response:** Claude replaced the known-value bullet. It added `linear` to the `--reposition` options,
to the Phase 6 and Phase 7 build steps (5 policies: none, tod, persistence, linear, mlp) and to D10.
**What I did:** accepted.
**How I checked it:** read the CLAUDE.md diff.

---

## Prompt 18: Phase 6, repositioning driven by the forecast (2026-12-11, Claude Code in PyCharm)

> Phase 6 (repositioning driven by the forecast). Follow CLAUDE.md, D10. Explain the plan in at most 5 lines first.
> 1. src/reposition.py: every reposition_interval (default 300 s) the simulator calls reposition(t, states, released, forecaster). For each vehicle type: idle units = on duty, free (free_at <= t) and not moving. That type's 6 predicted district counts become target numbers of idle units per district (proportional, largest-remainder rounding). Units are matched to districts greedily by travel time; a unit already in a target district keeps its place. A unit moves only if its target district differs from its current one and the trip to the waiting node takes <= max_move (default 900 s). A move sets location = waiting node and free_at = arrival, but it can be interrupted: a unit dispatched during a move starts from the next node on its move path, at the time it reaches that node, and moves.json records the shortened move.
> 2. run.py --reposition none|tod|persistence|mlp, plus --reposition-interval and --max-move. All four use the SAME rule and only the forecaster differs.
> 3. moves.json logs every move (responder_id, path, time, arrival). The Phase 4 validator already checks moves; add a fault test for an overlapping move if it is missing.
> 4. Tests: (a) a busy, off-duty or moving unit never moves; (b) with a forecaster that puts all demand in district k, idle units within max_move end up in district k; (c) the forecaster only ever receives released incidents (check with a test double); (d) models/forecaster.json is byte-identical before and after a simulation.
> End with: pytest output, run.py output for all four policies on data/Quickstart/Scenario1 (0 validator errors each), runtime per day per policy, a 5-line summary, SUGGESTION sentences.

**Response:**
- **New `src/reposition.py`:** the largest-remainder targets, "stay if your district needs you",
  then greedy matching by travel time, and the max_move limit.
- **Allocation:** `ResponderState.move` (`MoveInfo`) records a move under way. The single
  dispatch-option function starts a moving unit from the next node of its move, and a shared
  `location_at` helper holds the D5 base rule.
- **Simulator:** applies the moves and shortens a move when a dispatch interrupts it (a move cut
  before it left its first node is dropped).
- **run.py:** `--reposition none|tod|persistence|linear|mlp` (linear as agreed in Prompt 17) and
  `--max-move`.
- **Tests:** (a)–(d), largest remainder, dispatch during a move, a validator fault for an overlapping
  move, and a full day with mlp checked by the validator.
- **Results on Quickstart (0 validator errors each):**

  | Policy | Deadlines met | Moves |
  |---|---|---|
  | none | 39.5% | 0 |
  | tod | 42.4% | 176 |
  | persistence | 43.1% | 160 |
  | linear | 42.4% | 225 |
  | mlp | 44.8% | 209 (43 interrupted) |

- **Runtime:** 0.8 s (none) to 1.6 s per day.

**What I did:** *(fill in)*

**How I checked it:**
- pytest: 208 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- The first run with repositioning gave 30–33 `path_start` errors from the independent validator. The
  repositioning rule used a unit's last job location after a shift change instead of its base (D5).
  Claude fixed this with one shared location helper; afterwards all five policies have 0 errors.
- A test expectation for largest-remainder rounding was wrong; the code was right.

---

## Prompt 19: Phase 5 and Phase 6 sentences into the report (2026-12-11, Claude Code in PyCharm)

> add the suggestion in the report and keep it short also the on e of phase 5

**Response:** Claude added shortened versions of the Phase 5 and Phase 6 SUGGESTIONs to Part 2 of
`report.md`, under the headings **Forecaster** and **Repositioning**, and noted this in the
disclosure list.
**What I did:** accepted; *(check that I can explain every sentence, as for Part 1)*
**How I checked it:** the numbers match results/forecast_eval.md and models/forecaster.json (H 64,
lr 0.01, best epoch 365).

---

## Prompt 20: Phase 7, frozen evaluation (2026-12-11, Claude Code in PyCharm)

> Phase 7 (frozen evaluation). Follow CLAUDE.md. Explain the plan in at most 5 lines first.
> 1. src/evaluate.py: for every day in data/Evaluation (seed 73, never used for training or selection) run csp+none (baseline), greedy+none (allocation check), csp+tod, csp+persistence, csp+linear and csp+mlp, with the same tick, tau, reposition interval and max_move. Validate every plan; 0 errors required.
> 2. Write results/eval_per_day.csv (day, policy, every statistic) and results/eval.md: per policy the mean and standard deviation over days of deadlines met %, Critical on time %, priority-weighted missed, average response time, unhandled, overtime, number of moves and move time; then per policy vs csp+none the mean paired difference and days better / equal / worse, and the same for csp+mlp vs csp+tod and csp+mlp vs csp+persistence (does LEARNING help beyond moving?). Also report how many moves were cut short by a dispatch.
> 3. Add a second section to results/forecast_eval.md: the same forecast metrics on the evaluation days.
> 4. Only if there is time: repeat with an evaluation set generated at --demand-scale 0.7 (same seed).
> 5. Put the exact commands and seeds for generation, training and evaluation in README section 'Reproduce'.
> End with: both tables exactly as written by the script, total runtime, a 5-line summary. No interpretation: I write it.

**Response:**
- **`src/evaluate.py`:** runs 6 policies on 10 evaluation days. Every plan is validated, statistics
  included: 0 errors.
- **Results files:** `results/eval_per_day.csv` and `results/eval.md` (mean ± sd, plus paired
  differences with days better/equal/worse for deadlines met, Critical on time and weighted missed).
- **Forecast metrics:** `results/forecast_eval.md` now has a validation-day and an evaluation-day
  section. The validation numbers are unchanged from Phase 5.
- **Moves cut by a dispatch:** counted by the simulator (`SimulationResult.cut_moves`).
- **Demand scale 0.7:** run (`results/eval_scale07.md`, `eval_per_day_scale07.csv`).
- **README:** the Reproduce section now has every command and seed.
- **Runtime:** 43.6 s (scale 1.0) and 37.5 s (scale 0.7).

**What I did:** *(fill in: my interpretation)*

**How I checked it:**
- pytest: 210 passed, 1 skipped. The mutation sweep catches 35/35 mutants.
- The validation section of forecast_eval.md is identical to Phase 5.
- A synthetic test checks the paired better/equal/worse bookkeeping.
- The cut-move counter is at least the number of moves that do not end at a waiting node.

---

## Prompt 21: report fixes from the Claude chat review (2026-12-11, Claude Code in PyCharm)

> Fix my report to this information: *(pasted Claude chat review: two factual errors ("shifts the most", "smallest set"); add Interactions; Releases trigger + whole seconds; repositioning bug in Tests; Part 2: optimistic validation numbers + hit rates, why this problem, why DL not RL, training details, checks, what stays fixed; title page; disclosure: tools/versions, first prompt, how I checked, statement, the 50-epoch known-value error, keep 5–6 items)*

**Response:**
- **The two factual errors:** I had already fixed them myself.
- **Part 1:** added Interactions, the Releases clauses, and the repositioning bug in Tests.
- **Part 2:** Why this problem, Forecaster (training details, optimistic validation numbers plus
  hit rates, fair evaluation-day numbers), Checks and Evaluation (what stays fixed). A comment marks
  where my interpretation of results/eval.md goes.
- **Title page:** name and real GitHub URL.
- **Disclosure:** tools and versions, the first prompt word for word, how I checked, the final
  statement, and 6 items including the 50-epoch known-value error.
- **New file:** the claim "the busiest district changes per day" had no source yet, so Claude wrote
  `tools/hot_district.py` → `results/diagnostics/hot_district.md` (each district is the busiest on
  9–23 of 96 training days, for every vehicle type).
- **PDF draft:** title + 2 full content pages + a 1-page disclosure.

**What I did:** accepted.
**How I checked it:** every number in the new text matches its cited file.

---

## Prompt 22: Phase 8, wrap-up (2026-12-11, Claude Code in PyCharm)

> Phase 8 (wrap-up). Follow CLAUDE.md.
> 1. Make README.md match the code exactly: commands, options, files, decisions, layout. Remove anything that was not implemented. Fill numbers ONLY by copying them from results/ files, and say which file each table comes from.
> 2. requirements.txt = numpy, pytest (pinned minimum versions).
> 3. In a fresh clone in /tmp: create a venv, pip install -r requirements.txt, run the README's generation commands, pytest, python run.py data/Quickstart/Scenario1, and one evaluation day with the frozen model. Report every failure; do not fix silently.
> 4. List every test file with its number of tests.
> 5. Show git status and confirm: data/ and output/ are ignored; models/forecaster.json and results/ are committed.
> 6. Add A2 mutants to tools/mutation_sweep.py: team arrival = min instead of max; duty check removed in the dispatch option; base reset at a new shift removed; D5 next-shift check removed; ReLU derivative removed in backprop; scaler fitted on training + validation; feature window including incidents after t; early stopping keeping the last instead of the best weights. Every one must be caught; report the new total.
> Do not touch report.md.

**Response:**
- **README rewritten to match the code.** The target README had several claims that were no longer
  true:
  - the old D3 order;
  - "moves are not interruptible" listed as a limitation;
  - a report path in docs/a1;
  - `linear` missing.

  The result tables are copied programmatically from `results/baseline.md`, `forecast_eval.md` and
  `eval.md`, with each file named.
- **requirements.txt:** already `numpy>=1.26`, `pytest>=8`, so unchanged.
- **Mutants:** 8 A2 mutants added; **43 of 43 caught**. Making the scaler mutant catchable needed a
  small refactor: `standardise()` in train_forecaster plus a test. The README claim "training is
  deterministic for a fixed seed" had no test, so Claude added one.
- **Fresh clone (/tmp):** the clone plus a copy of the working tree, because Phase 8 was not
  committed yet. No failures:
  - all 4 generation commands work, and the generated incidents are identical to the originals;
  - 212 passed, 1 skipped;
  - the Quickstart run gives 39.5% with 0 errors;
  - `data/Evaluation/Scenario1 --reposition mlp` gives 62.0% with 0 errors, the same as
    `eval_per_day.csv`;
  - `models/forecaster.json` has the same hash.
- **Observation:** both runs write to `output/Scenario1` by default, so the second overwrites the
  first. Not changed.

**What I did:** accepted.
**How I checked it:** the fresh-clone outputs above; `git check-ignore` for data/ and output/; `git ls-files` for models/ and results/.

---

## Prompt 23: keep the report at 2–3 pages + review points (2026-12-11, Claude Code in PyCharm)

> Make sure that it is between 2-3 pages. This is my feedback: *(pasted Claude chat review: add that the MLP hit rate is 85.1% on both validation and evaluation days; watch the length, trim "Why the score dropped" and "Checks" to one sentence each; optionally add the score-drop item to the disclosure; still to write: results with all 6 policies and paired days for MLP vs none / tod / persistence, my interpretation, limitations, Part 3)*

**Response:**
- **Forecaster:** added the 85.1%-on-both-sets clause.
- **Trims:** cut "Why the score dropped" and "Checks" to one sentence each.
- **Results:** added the results table (6 policies, copied from results/eval.md) and the paired table
  for MLP vs none / time of day / persistence.
- **Disclosure:** added the score-drop item (the page had room).
- **Word budgets:** an A4 PDF render shows content on 2.25 pages after the title page. The comment
  for my interpretation, limitations and Part 3 now gives budgets (120 / 60 / 3 × 70 words) that fill
  page 3 and no more. The interpretation, limitations and Part 3 are left for me to write.

**What I did:** accepted.
**How I checked it:** the table values match results/eval.md, and I read the PDF render.

---

## Prompt 24: drafting the last report sections within the budget (2026-12-11, Claude Code in PyCharm)

> help me write the last sections so that it is within the budget

**Response:** Claude drafted the results interpretation (about 115 words), the limitations (about 45)
and Part 3 (three improvements of about 60–70 words each: re-planning, decision-aware learning, RL
for waiting places). Every number comes from results/eval.md or results/diagnostics/idle_capacity.md.
The disclosure page now says these sections were drafted by Claude Code. A4 render: title page + 3
content pages (the third about 80% full) + 1 disclosure page.
**What I did:** *(fill in: read each sentence and check that I can defend it)*
**How I checked it:**
- 0.4 points = 52.3 − 51.9;
- +1.5 on 5/0/5 days, +2.07 on 7/0/3, and +0.02 on 5/1/4 come from the paired table;
- greedy −10.89 on 0/0/10 days;
- 1.3–3.9 idle units per type come from idle_capacity.md.

---

## Prompt 25: output folder clash, final PDF, commit (2026-12-11, Claude Code in PyCharm)

> Output folder clash (small). Both data/Quickstart/Scenario1 and data/Evaluation/Scenario1 default to output/Scenario1, so the second run overwrites the first. Have Claude Code use --out in the README examples. That takes one minute.
>
> Only after the report is final: export the PDF, check it's at most 4 + 1 pages, then: commit and all that

**Response:**
- **README:** the run examples now use `--out` (output/quickstart, output/quickstart-generated,
  output/quickstart-mlp). The `--out` option row explains the name clash.
- **report.md:** the skeleton guidance comments were removed, as the skeleton asks before exporting.
- **report.pdf:** exported as A4, 5 pages = title + 3 content pages + 1 disclosure page (≤ 4 + 1).
- **Git:** tests run, then Phase 8 committed on its branch, merged into main, tagged `a2-submission`,
  and pushed.

**What I did:** accepted.
**How I checked it:** the page count of report.pdf; pytest before the commit.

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

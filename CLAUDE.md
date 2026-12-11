# Emergency Response System: Assignment 2 (multi-skill, shifts, releases, deep learning)

Student project for the AI practicum (Artificial Intelligence, Universiteit Antwerpen).
This repo already contains the Assignment 1 system (git tag `a1-submission`): a Bayes net road model,
an HMM traffic model, A* routing, CSP allocation, an online simulator and an independent validator.
Assignment 2 adapts that system to multi-skill incidents, responder shifts and generated incident
releases, and then adds ONE deep learning component.

The student defends every line in a CLOSED-BOOK oral exam, including a question in which one
requirement changes. Understanding matters more than features. Deadline: 11 December 2026, 23:59.

## How to work with me
- Build ONE phase at a time, in the order below. Never start the next phase until the student says so.
- Before coding a phase, explain the change in at most 5 lines and link it to the course:
  A1 = Bayes nets, HMMs, search, CSP; ML1 = training/validation/test sets, overfitting;
  DL1 = perceptron, MLP, ReLU, quadratic loss, backpropagation, gradient descent, early stopping.
- Keep A1 behaviour. Every A1 test must still pass at the end of every phase. The A1 scenarios have no
  `shifts.csv` (everyone is always on duty) and only single-skill incidents. If an A1 test has to
  change, stop and explain why BEFORE changing it.
- Keep code simple, typed, and commented where the theory shows up. Dependencies: the standard
  library, numpy (for the MLP only) and pytest. No PyTorch, scikit-learn or pandas.
- Every phase ends with passing tests, the exact commands to run them, and a 5-line summary of WHICH
  components changed and HOW (their inputs, constraints or interactions). The report needs this.
- If you are unsure about a number or a property, write a test or a script. Never just claim it.
- Do not modify the provided files in `generator/` (`incident_generator.py`, `demand_process.py`,
  `city/`, `README.md`).
- Never hardcode anything you learn from reading `generator/demand_process.py` into the planner or the
  model: district orders, phase times, templates, the scarce-skill windows. The model learns patterns
  from training days; the planner uses only released incidents and public data.

## Report and LLM rules (assignment section 7)
- help the student write into the report through observations and conversation had with student.
- make sure student understands the report and make it as small as possible preferably 2-3 pages with 2 being preferred over 3
- Never present an experiment as done unless you ran it in this session and showed its output.

## No-leakage rules (apply to every line of code)
1. The planner and the forecaster see only incidents with timestamp <= the current time (released
   incidents), the clock, and public data: city graph, responders, shifts, road reports, traffic
   observations and probability tables.
2. Never use as input: generator seeds, split names, day indices, scenario folder names, hidden
   generator state, or future incident rows.
3. Scalers, means and model weights are fitted on TRAINING days only. Hyperparameters are chosen on
   VALIDATION days only. EVALUATION days (seed 73) are used once, with a frozen model file.
4. Keep whole days together in every split.

## Run (target; Phase 8 makes the README match what exists)
```
python run.py <scenario folder> [--policy csp|greedy] [--reposition none|tod|persistence|linear|mlp]
python run.py --generate --seed 42 --split training --day 0 [same options]
    other options: --out DIR, --tick 1, --tau 0.5, --reposition-interval 300, --max-move 900,
                   --unobserved-traffic 1.0, --node-limit 100000
    writes plan.json, moves.json, statistics.txt; then runs the validator (exit code 1 on errors)
python -m src.train_forecaster   # -> models/forecaster.json, results/forecast_training.csv
python -m src.evaluate           # -> results/eval_per_day.csv, results/eval.md, results/forecast_eval.md
```
Data (generated, NOT committed): `data/Scenarios` (seed 42: 96 training + 24 validation days),
`data/Evaluation` (seed 73: 10 evaluation days), `data/Quickstart/Scenario1` (seed 42, training day 0).
Units: metres, metres/second, seconds. Deadlines are ABSOLUTE times; the horizon is 43200 s.

## Layout (target)
```
run.py
generator/                provided package, unchanged: incident_generator.py, demand_process.py, city/, README.md
src/data_loader.py        A1 + required_skills, shifts.csv, load_city()
src/duty.py               NEW  on_duty, shift_containing, next_shift_start
src/bayes.py hmm.py cost_model.py search.py      A1 models, unchanged
src/allocation.py         RouteCache, duty-aware dispatch options, teams, CSP + greedy
src/incident_source.py    NEW  IncidentSource protocol, CsvReplay, GeneratorSource
src/simulator.py          tick loop, pending pool, reposition hook
src/statistics.py         A1 statistics + v2 statistics
src/validator.py          independent: teams, duty, moves, statistics
src/districts.py          NEW  districts, waiting nodes, skill -> vehicle type
src/features.py           NEW  features and targets from released incidents only
src/mlp.py                NEW  numpy MLP, backpropagation, mini-batch gradient descent
src/train_forecaster.py   NEW  training, early stopping, grid search on validation days
src/forecasters.py        NEW  tod / persistence / linear / mlp behind one interface
src/reposition.py         NEW  repositioning rule for idle units
src/evaluate.py           NEW  frozen evaluation on held-out days
src/experiments.py        A1 experiments (must keep working on the A1 scenarios)
models/forecaster.json    saved weights + scaler + configuration (committed)
results/                  script outputs used in the report (committed)
tests/                    one test file per module
docs/a1/                  Assignment 1 report, prompt log, CLAUDE.md, README
Scenarios/{small,medium,large}   A1 scenarios, kept as regression tests
```

## Build order
0. Kick-off, no code: read the docs and code, summarise the changes, list risky decisions, and run the
   unchanged A1 code on `data/Quickstart/Scenario1`.
1. Loader v2 + duty: `required_skills`; optional `shifts.csv` ([start, end), validated); `load_city()`;
   `src/duty.py`.
2. Allocation v2: one RouteCache per simulation; duty-aware dispatch options (D4, D5); minimal-cover
   teams (D1, D2); a CSP over teams with MRV, forward checking and branch and bound, using objective D3;
   greedy over teams. Golden test: the A1 scenarios give the A1 results. Brute-force test on small
   multi-skill rounds.
3. Releases + simulator v2 + statistics v2 + run.py: IncidentSource (CsvReplay, GeneratorSource), tick
   loop, pending pool, reposition hook. Both run modes must give identical plans. No-clairvoyance test.
   Under 10 s per day.
4. Validator v2 (independent: no imports from allocation, simulator or duty) + fault injection +
   baseline freeze in `results/baseline/`.
5. Forecaster: districts, features, a numpy MLP with a gradient check, training with early stopping
   and a small grid, `models/forecaster.json`, four forecasters behind one interface,
   `results/forecast_eval.md`.
6. Repositioning (D10): the same rule for tod / persistence / linear / mlp, `moves.json`, and a
   frozen-model test.
7. Frozen evaluation on `data/Evaluation`: 5 policies (none, tod, persistence, linear, mlp: four
   forecasts of increasing quality), compared per day, `results/eval.md`.
8. Wrap-up: the README matches the code, fresh-clone reproduction, test counts.

## Design decisions
These A1 decisions still hold unless replaced below:
- tau = 0.5, with the expected status multiplier given that the road is passable;
- unreported roads use the weather prior;
- the traffic belief at t = 0 (filtered, plus one prediction step) is used all day;
- traffic multipliers are Low 1.0, Medium 1.25, High 1.5, and unobserved traffic is 1.0;
- roads are directed and deadlines are soft;
- priority weights are Critical 8, High 4, Medium 2, Low 1;
- response time = arrival − timestamp;
- deadlines met counts ALL incidents (unhandled = missed).

- **D1 Multi-skill.** An incident is served by a TEAM whose capabilities together cover all required
  skills. Team arrival = the latest member arrival ("all skills on scene"). The incident is late iff
  team arrival > deadline. Work starts at team arrival. Every member is busy until finish = team
  arrival + time_required, and is then at the incident location. Each member has its own plan entry
  (own path, own start) with the shared incident_id. A member is busy from its own start until the
  team's finish, including any wait on scene. Response time is per incident: team arrival − timestamp.
- **D2 Minimal covers.** A team never contains a member that adds no new skill, so team size <= the
  number of required skills.
- **D3 CSP objective**, lexicographic: (priority-weighted late, total team size, total response time):
  never send two units when one arrives on time.
- **D4 On duty vs free.** On duty = inside a shift [start, end). Free = no job or move in progress. A
  job may only START while the responder is on duty; it may continue after the shift ends (overtime,
  reported as a statistic). Start = departure time, also for queued jobs: max(now, free_at) must lie
  inside a shift.
- **D5 Shift change.** After a shift ends, the responder is at its base (start_location) when its next
  shift starts. Travel home is not modelled. Every gap between shifts in this roster is 7200 s; the
  longest expected trip between two nodes is 1350 s (1131 s from a base) and the longest time_required
  over all 130 generated days is 2400 s, so 1350 + 2400 < 7200 and a job cannot run into the next
  shift. A responder may only join a team whose finish is before that responder's next shift start.
  For a single responder this always holds (1350 + 2400 < 7200); it can only bind when a teammate's
  queue delays the team. Phase 2 implements it as part of the dispatch option.
- **D6 Releases.** Poll `release_until(t)` every tick (1 s) and dispatch in the second of release.
  Incidents that cannot be assigned stay pending and are retried every tick until the end of the day.
  Run the CSP only when the pending pool is not empty AND something changed since the last attempt (a
  new release, a responder became free, a shift started). All A1 incidents were handled, so retrying
  cannot change the golden results.
- **D7 Commitment.** Assignments are committed immediately, with no pre-emption (as in A1).
- **D8 Static costs.** Edge costs are static for the day (A1 decision 3), so there is one RouteCache per
  simulation.
- **D9 Districts.** A 3 x 2 grid over the city's bounding box. The waiting node of a district = its
  node with the lowest mean expected travel time to the other nodes of that district. Mean travel time
  FROM the waiting node to the other nodes of its district, on directed roads.
- **D10 Learning decision.** Every 300 s, idle units (on duty, free, not moving) are spread over the
  districts in proportion to the forecast next-hour demand for their vehicle type. Trips longer than
  900 s are not made. A move ends at the district's waiting node. A move can be interrupted: a unit
  dispatched during a move starts from the next node on its move path, at the time it reaches that
  node; moves.json records the shortened move. Baseline `none` = wait where the last job ended (A1
  decision 8). `tod`, `persistence`, `linear` and `mlp` use the SAME rule with a different forecaster.
- **D11 Data.** Seed 42: 96 training + 24 validation days. Seed 73: 10 evaluation days. Demand scale 1.0.
- **D12 No leakage.** See "No-leakage rules" above.

## Forecaster specification (Phase 5)
- Vehicle-type demand: map each skill to the vehicle type that holds it most often in `responders.csv`.
  An incident adds 1 for each distinct vehicle type among its skills.
- Features at time t (80 values): counts per (district, vehicle type) in [t−15m, t), [t−30m, t),
  [t−60m, t) and [t−120m, t) (72); sin and cos of the time of day (2); a one-hot of the 2-hour clock
  block (6).
- Target (18 values): counts per (district, vehicle type) in [t, t+60m). One sample every 300 s, for
  t in [1800, 39600].
- Model: 80 → H (ReLU) → 18 (linear). Loss 0.5 · MSE. Mini-batch gradient descent (batch 64), He
  initialisation, fixed seed. Standardisation is fitted on training samples. Early stopping on
  validation loss (patience 20, keep the best weights). Grid: H in {16, 32, 64} × learning rate in
  {0.01, 0.003}, chosen on validation loss.
- Baselines behind the same interface: `tod` (mean target per clock time over training days),
  `persistence` (counts of the last 60 min), `linear` (no hidden layer, same trainer).
- Metrics: MSE over the 18 outputs, and the hottest-district hit rate per vehicle type.
- Saved: `models/forecaster.json` (weights, scaler, feature config, H, learning rate, seed, training
  and validation day lists, best epoch).

## Known values (verified on 11 Dec 2026 with the provided package; use as test expectations)
- City: 150 nodes, 558 directed roads, 30 responders, 70 shift rows (every responder has shifts).
- Bounding box: x 29–14233, y 1–9212. The 3 x 2 grid gives 6 districts of 25 nodes each.
- Bases by district: 0 = H1, P1; 1 = H2, P2; 2 = F3, P3; 3 = F1; 4 = F2; 5 = H3. So each vehicle
  type has bases in only 3 districts (ambulances 0, 1, 5; fire trucks 2, 3, 4; police 0, 1, 2).
- All 558 roads have reports and 220 have traffic observations. Max speed is 30 m/s, and the A1 A*
  heuristic is admissible on this city.
- A1 cost model at tau 0.5: 31 roads are unusable, but every node is reachable from every base and back.
- On duty at any minute: 17–25 responders (mean 20). Skills with only 2 holders on duty at some time:
  CPR, Fire suppression, Law enforcement, Life support, Pumping operations.
- Generated days (seed 42, first 16 days):
  - 379–473 incidents per day (mean 411);
  - 39.8% need two skills, and none needs more than two;
  - 72 incidents share their exact second with another incident;
  - every incident can be covered by ONE responder who is on duty at its release;
  - 'Medical emergency;Rescue' occurs about 17 times per day, and only R5 and R10 cover it alone.
- Slack (deadline − timestamp): Critical 240–600 s, High 480–1050 s, Medium 541–1800 s,
  Low 1500–2700 s. time_required: 360–2394 s.
- `data/Quickstart/Scenario1` (seed 42, training day 0) has 420 incidents. The unchanged A1 code on it:
  - runs in 0.5 s;
  - handles 239/420: all 181 two-skill incidents are dropped by the string comparison;
  - starts 81 of its 239 assignments while the responder is off duty;
  - its validator reports 0 errors.
- A1 results that must not change (CSP, tau 0.5), as in the A1 README:
  - small: 28.6% deadlines met, weighted missed 24;
  - medium: 91.7%, 4;
  - large: 65.0%, 36.
  All A1 timestamps are whole seconds, so tick = 1 reproduces the A1 rounds.
- Generator API: `IncidentGenerator(seed=42, day=0, split='training', demand_scale=1.0)`.
  `.release_until(t)` returns dicts whose timestamp, deadline and time_required are ints.
  `incident_generator.py` imports `demand_process` by absolute name, so put `generator/` on `sys.path`
  before importing it.
- The 12-day exploratory sketch overfitted after about 50 epochs; with 96 training days the best
  epochs were 365-1000 (results/forecast_training.csv, Phase 5 grid).

# Emergency Response Decision-Support System (Assignment 2)

AI practicum (Artificial Intelligence, Universiteit Antwerpen), Emergency Response assignment 2.
Author: Manasseh Ophalfens.

Assignment 2 extends the Assignment 1 system (git tag `a1-submission`) in four ways:

- **Multi-skill incidents.** An incident can need several skills. It is served by a *team* of
  responders that together bring every required skill to the scene.
- **Shifts.** Every responder has public on-duty intervals. A responder can be *free* (no job) without
  being *on duty*, and the other way round.
- **Generated incident releases.** Incident days come from the provided generator. The planner only
  sees an incident once `release_until(t)` has released it.
- **Deep learning.** A small neural network (an MLP written by hand in numpy) forecasts next-hour
  demand per district and vehicle type from the incidents released so far. The forecast decides
  where idle responders wait.

| Technique | Where | What it does here |
|---|---|---|
| Bayesian reasoning | `src/bayes.py` | P(road status \| weather, reports) for every directed road (unchanged from A1) |
| Hidden Markov Model | `src/hmm.py` | Forward algorithm: current traffic level per road (unchanged from A1) |
| Search (A\*) | `src/search.py` | Fastest route between two nodes on expected travel times (unchanged; results cached per day) |
| Constraint-based allocation | `src/allocation.py` | CSP over *teams*: backtracking + MRV + forward checking + branch and bound, duty-aware |
| Deep learning | `src/mlp.py`, `src/train_forecaster.py` | MLP demand forecaster, trained with backpropagation and early stopping |

The design, results and reflection are in the report (`report.md`). This README is enough to
install, run, reproduce and understand the code.

---

## 1. Quick start

**Requirements:** Python 3.10 or newer (developed on 3.12), numpy and pytest.

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Generate the example day and run it** (writes to `output/quickstart/`):

```bash
python generator/incident_generator.py --seed 42 --output data/Quickstart/Scenario1
python run.py data/Quickstart/Scenario1 --out output/quickstart
```

Expected console output:

```
Scenario1 (policy csp, tau 0.5, unobserved traffic 1.0): 414/420 handled, 30 responders, avg response 2403.4 s, deadlines met 39.5% -> output/quickstart
plan valid: 0 errors, 254 warnings
```

The same day, released directly by the generator instead of read from the CSV, gives the identical
plan:

```bash
python run.py --generate --seed 42 --split training --day 0 --out output/quickstart-generated
```

With repositioning driven by the trained forecaster:

```bash
python run.py data/Quickstart/Scenario1 --reposition mlp --out output/quickstart-mlp
```

**Options:**

| Option | Default | Meaning |
|---|---|---|
| `--out DIR` | `output/<folder name>` or `output/generated-<split>-<seed>-<day>` | Where `plan.json`, `moves.json` and `statistics.txt` are written. Folders in `data/Scenarios` and `data/Evaluation` share names (`Scenario1`, ...), so pass `--out` to keep runs apart |
| `--policy csp\|greedy` | `csp` | The CSP allocator, or the greedy baseline |
| `--reposition none\|tod\|persistence\|linear\|mlp` | `none` | Where idle responders wait: stay put (baseline), or follow a forecast (section 5). Needs an A2 city |
| `--tick S` | `1` | How often (s) new incidents are released and pending incidents are retried |
| `--reposition-interval S` | `300` | How often (s) idle responders are repositioned |
| `--max-move S` | `900` | Repositioning trips longer than this are not made |
| `--tau T` | `0.5` | A road is unusable if P(Blocked) ≥ T |
| `--unobserved-traffic M` | `1.0` | Traffic multiplier for roads without traffic observations (≥ 1) |
| `--node-limit N` | `100000` | CSP search nodes per round |
| `--generate --seed --split --day [--demand-scale]` | | Release incidents from the generator instead of a folder |

`run.py` writes the outputs, then validates what it wrote with the independent validator. Exit code
0 = valid plan, 1 = validator errors, 2 = invalid options.

**Tests:**

```bash
pytest                                              # 212 passed, 1 skipped (the opt-in mutation sweep)
RUN_MUTATION_SWEEP=1 pytest tests/test_mutation_sweep.py -s   # 43 injected bugs, all must be caught (about 4 min)
```

---

## 2. Reproduce the results

Generated days are not committed. These commands regenerate them exactly: the same seed, split, day
index and demand scale give the same incidents.

```bash
# 1. Data
python generator/incident_generator.py --seed 42 --output data/Quickstart/Scenario1          # example day (training day 0)
python generator/incident_generator.py --seed 42 --training 96 --validation 24 --output data/Scenarios
python generator/incident_generator.py --seed 73 --evaluation 10 --output data/Evaluation
python generator/incident_generator.py --seed 73 --evaluation 10 --demand-scale 0.7 --output data/Evaluation_scale07

# 2. Train the forecaster (seed 2026; training days for fitting, validation days for selection)
python -m src.train_forecaster        # -> models/forecaster.json, results/forecast_training.csv

# 3. Frozen evaluation (6 policies x 10 evaluation days, every plan validated; about 45 s)
python -m src.evaluate                # -> results/eval_per_day.csv, results/eval.md, results/forecast_eval.md
python -m src.evaluate --data data/Evaluation_scale07 --tag _scale07   # -> results/eval_scale07.md, eval_per_day_scale07.csv

# Other result files
python tools/freeze_baseline.py       # -> results/baseline/, results/baseline.md (csp, --reposition none)
python tools/diagnostics_phase3.py    # -> results/diagnostics/ (objective variants, attribution, idle capacity)
```

Seeds: generator seed 42 (training, validation, example day), seed 73 (evaluation), demand scale 1.0
(0.7 for the extra set); forecaster training seed 2026 (initialisation and shuffling).
`models/forecaster.json` is committed. It contains the weights, the standardisation (fitted on
training days only), the feature configuration, the chosen hyperparameters, the training seed and the
names of the training and validation days. Step 3 therefore works without step 2.

---


## 3. Data

- `generator/`: the provided package, **unchanged**: `incident_generator.py`, `demand_process.py`,
  `city/` (the seven fixed city files, including `shifts.csv`) and the package `README.md`.
- `data/`: generated days (git-ignored). Each scenario folder holds a copy of the city files plus
  `incidents.csv`. `data/Scenarios/splits.csv` and `data/Evaluation/splits.csv` map each folder to its
  split.
- `Scenarios/small|medium|large`: the three Assignment 1 scenarios, kept as regression tests (see
  `docs/a1/README_a1.md` for the naming). They have no `shifts.csv`, so every responder is always on
  duty, and every incident needs one skill. The A2 code reproduces the A1 results on them exactly.

`run.py` accepts any scenario folder with the seven A1 files plus an optional `shifts.csv`.

---

## 4. Output files

### plan.json

The same format as in Assignment 1: a list of `{responder_id, incident_id, path, time}`, sorted by
`time`. A two-skill incident served by two responders produces **two entries** with the same
`incident_id`, each with that responder's own path and start time.

- `time` (s) is when the responder leaves. It is never earlier than the incident's timestamp
  (incidents are unknown before then), and it always falls inside one of the responder's shifts.
- `path` starts where the responder is at that moment: its base at the start of a shift, the
  previous incident, the waiting node it was moved to, or (if it was dispatched during a move) the
  node of its move path where it turned off.

### moves.json

The repositioning trips of idle responders: `{responder_id, path, time, arrival}`. A move that was
interrupted by a dispatch is recorded up to the node where the responder turned off. The list is
empty for `--reposition none`.

### statistics.txt

It starts with the four Assignment 1 statistics in the same format and with the same definitions:
incidents handled, responders used, average response time, and deadlines met (over **all**
incidents), followed by the A1 details (per priority, weighted missed, late and unhandled incidents).
For an A2 city (a folder with `shifts.csv`, or `--generate`) an "Assignment 2 details" block adds:

- deadlines met for one-skill and for two-skill incidents;
- incidents still unhandled at the end of the day;
- overtime (work done after a shift ended);
- team sizes;
- the number of repositioning moves and their total travel time;
- the number of allocation rounds, rounds with two or more incidents, and rounds in which two
  incidents had a responder in common (the only case where the CSP's fixed job order can matter).

Definitions:

- **Response time** = team arrival − incident timestamp, where team arrival = the arrival of the last
  team member (all skills on scene).
- **On time** = team arrival ≤ deadline (an absolute time).
- All times are **expected** times under the model (Bayesian road status + HMM traffic), as in A1.

### results/

These are the files the report uses, all written by scripts (section 2):

| File | Written by | Contents |
|---|---|---|
| `a1_before.txt` | by hand from a run of the A1 code | The unchanged A1 code on the example day |
| `small-csp/` … `large-greedy/` | A1 | The A1 results (golden test) |
| `baseline.md` and `baseline/` | `tools/freeze_baseline.py` | The adapted model without learning (CSP, `--reposition none`) |
| `diagnostics/` | `tools/diagnostics_phase3.py`, `tools/hot_district.py` | Objective variants, attribution of the score drop, idle capacity, busiest districts |
| `forecast_training.csv` | `src/train_forecaster.py` | Training and validation loss per epoch of the chosen network |
| `forecast_eval.md` | `src/evaluate.py` | Forecast accuracy of the four forecasters on validation and evaluation days |
| `eval_per_day.csv` and `eval.md` | `src/evaluate.py` | Evaluation per day and per policy, with paired differences |
| `eval_per_day_scale07.csv` and `eval_scale07.md` | `src/evaluate.py --tag _scale07` | The same at demand scale 0.7 |
| `experiments.md` | `src/experiments.py` | A1 sensitivity analysis and Monte Carlo (A1 scenarios) |

---

## 5. How it works

```
road_reports + road_probabilities ─► Bayes net ─┐
observed_traffic + traffic_probabilities ─► HMM ┼─► cost model ─► A* routes (cached for the day)
city_graph ─────────────────────────────────────┘                        │
                                                                         ▼
generator / incidents.csv ─► release_until(t) ─► pending pool ─► CSP over teams (duty-aware) ─► plan.json
responders + shifts.csv ───────────────────────────────────────────────┘         │
released incidents ─► features ─► forecast ─► repositioning of idle units ─► moves.json
                                              statistics.txt + independent validator
```

1. **Road and traffic models** (`bayes.py`, `hmm.py`, `cost_model.py`): unchanged from A1. Edge costs
   are computed once per day, so one `RouteCache` serves the whole simulation.
2. **Duty** (`duty.py`): a responder is on duty inside a shift [start, end). A job may only *start*
   while the responder is on duty. It may run past the end of the shift, and that time is counted as
   overtime. When a new shift starts, the responder is at its base. A member may only join a team
   that finishes before its next shift starts.
3. **Teams** (`allocation.py`): for an incident with skills K, the candidate teams are the minimal sets
   of eligible responders whose capabilities cover K: every member adds a skill the others lack. The
   team arrives when its last member arrives, and every member stays until the work is done.
4. **CSP** (`allocation.py`): one round over all pending incidents whenever something changed (a new
   release, a responder becoming free, a shift starting). Variables = pending incidents. Values =
   candidate teams. Constraints: skill coverage, duty, reachability, one job at a time (queueing
   allowed), the next-shift rule. Deadlines are soft. The objective is lexicographic:
   (priority-weighted late, total team size, total response time). Search uses backtracking, MRV
   (fewest on-time teams), forward checking and branch and bound. Known limitation (from A1): MRV
   fixes the order in which a shared responder does its jobs.
5. **Releases** (`incident_source.py`, `simulator.py`): every tick (1 s) the simulator calls
   `release_until(t)` on the generator or on a CSV replay that follows the same rule. Released
   incidents join a pending pool and are dispatched in the same second if possible. Assignments are
   committed immediately (no pre-emption).
6. **Forecaster** (`districts.py`, `features.py`, `mlp.py`, `train_forecaster.py`, `forecasters.py`):
   the city is split into a 3 × 2 grid of districts (25 nodes each). Each skill counts as demand for
   the vehicle type that holds it most often.
   - Input (80 values): demand per (district, vehicle type) over the last 15, 30, 60 and 120 min,
     sin/cos of the time of day and the 2-hour clock block. Only released incidents are used.
   - Output (18 values): expected demand per (district, vehicle type) in the next 60 min.
   - Network: 80 → H (ReLU) → 18, trained by mini-batch gradient descent (batch 64, He
     initialisation, seed 2026) on 0.5 · MSE with backpropagation. Inputs are standardised with the
     training days' mean and standard deviation; early stopping (patience 20) and the grid
     H ∈ {16, 32, 64} × learning rate ∈ {0.01, 0.003} use the validation days. Chosen: H 64,
     learning rate 0.01, best epoch 365 (`models/forecaster.json`).
   - Baselines behind the same interface: `tod` (mean per clock time over training days),
     `persistence` (last 60 min), `linear` (no hidden layer, same trainer).
7. **Repositioning** (`reposition.py`): every 300 s, the idle units (on duty, free, not moving) of each
   vehicle type are spread over the districts in proportion to that type's forecast (largest-remainder
   rounding). A unit already in a district that needs it stays; the others are matched greedily by
   travel time and drive to the district's waiting node (lowest mean travel time to the district's
   other nodes) only if the trip takes at most 900 s. A dispatch during a move starts from the next
   node on the move path. `tod`, `persistence`, `linear` and `mlp` use the same rule, which separates
   the value of *learning* from the value of *moving*.

---

## 6. Design decisions

| # | Decision | Choice |
|---|---|---|
| A1 | Road status, traffic, routing, soft deadlines, weights | Unchanged from Assignment 1 (`docs/a1/README_a1.md`) |
| D1 | Multi-skill incident | A team covers all skills; team arrival = the last member's arrival; every member busy until team arrival + time_required |
| D2 | Team size | Minimal covers only (no member that adds no skill); size ≤ number of required skills |
| D3 | CSP objective | (priority-weighted late, total team size, total response time), lexicographic |
| D4 | On duty vs free | A job may only start on duty (start = max(now, free_at)); overtime allowed and reported |
| D5 | Shift change | The responder is at its base when its next shift starts; a member must finish before its next shift starts |
| D6 | Releases | Polled every 1 s; unassignable incidents stay pending and are retried when something changes |
| D7 | Commitment | Immediate, with no pre-emption |
| D8 | Route costs | Static for the day; one route cache per simulation |
| D9 | Districts | A 3 × 2 grid over the city's bounding box; waiting node = lowest mean travel time FROM it to the district's other nodes |
| D10 | Learning decision | The forecast moves idle units every 300 s; no trips over 900 s; moves can be interrupted; baseline = stay put |
| D11 | Data | Seed 42: 96 training + 24 validation days; seed 73: 10 evaluation days; scale 1.0 |
| D12 | No leakage | Released incidents + public data only; fitted on training days; selected on validation days; frozen for evaluation |

---

## 7. Repository layout

| Path | Contents |
|---|---|
| `run.py` | Entry point (section 1) |
| `generator/` | Provided package, unchanged |
| `src/data_loader.py` | Reads and checks a scenario folder or the city (skills, optional shifts) |
| `src/duty.py` | On-duty checks |
| `src/bayes.py`, `hmm.py`, `cost_model.py`, `search.py` | A1 models, unchanged |
| `src/allocation.py` | Route cache, dispatch options, teams, duty-aware CSP and greedy baseline |
| `src/incident_source.py` | Generator and CSV release sources |
| `src/simulator.py` | Online simulation: releases, pending pool, repositioning hook, moves |
| `src/statistics.py` | Statistics and the `statistics.txt` text |
| `src/validator.py` | Independent plan validator (imports no planner code) |
| `src/districts.py`, `features.py`, `mlp.py`, `train_forecaster.py`, `forecasters.py` | Deep learning component |
| `src/reposition.py` | Repositioning rule |
| `src/evaluate.py` | Frozen evaluation on held-out days |
| `src/experiments.py` | A1 sensitivity analysis and Monte Carlo |
| `tools/` | Mutation sweep, baseline freeze, diagnostics, forecast evaluation |
| `models/forecaster.json` | The trained, frozen model |
| `results/` | Outputs used in the report (section 4) |
| `tests/` | Test files (section 8) |
| `docs/a1/` | Assignment 1 README, prompt log and CLAUDE.md |
| `report.md`, `PROMPTS.md`, `CLAUDE.md` | Report source, LLM prompt log, instructions given to the coding assistant |

---

## 8. Testing

- **Regression:** the A1 scenarios give byte-identical `plan.json` and `statistics.txt` to the
  committed A1 results (single skill, no shifts).
- **Exactness:** the CSP equals a brute force over every incident order and team on random
  multi-skill rounds without a shared responder, and is never better than it otherwise.
- **Rules:** off-duty responders are never dispatched; a job may overrun a shift; a responder starts a
  new shift at its base; no team contains a member that adds no skill; no member works into its next
  shift; a dispatch during a move starts from the next node.
- **Releases:** CSV replay and the generator give the same plan; changing incidents after time T
  never changes an assignment that starts before T (no clairvoyance).
- **Validator fault injection:** a missing skill, an off-duty start, a start before the timestamp,
  overlapping activities (jobs and moves), a wrong path start after a shift or a move, a broken path,
  a next-shift violation and a statistics mismatch are each caught with the expected error.
- **Learning:**
  - gradients match finite differences;
  - features never change when a future incident is added;
  - the scaler is fitted on training days only;
  - training is deterministic for a fixed seed;
  - the model file is byte-identical before and after a simulation.
- **Mutation sweep:** 43 injected bugs (35 from A1, 8 for A2), all caught.

Number of tests (213 collected: 212 run by default, the mutation sweep is opt-in):

| Test file | Tests |
|---|---|
| `tests/test_allocation.py` | 40 |
| `tests/test_bayes.py` | 7 |
| `tests/test_data_loader.py` | 20 |
| `tests/test_districts.py` | 3 |
| `tests/test_duty.py` | 5 |
| `tests/test_evaluate.py` | 2 |
| `tests/test_experiments.py` | 15 |
| `tests/test_features.py` | 3 |
| `tests/test_forecasters.py` | 9 |
| `tests/test_hmm.py` | 9 |
| `tests/test_incident_source.py` | 2 |
| `tests/test_mlp.py` | 5 |
| `tests/test_mutation_sweep.py` | 1 |
| `tests/test_reposition.py` | 10 |
| `tests/test_search.py` | 17 |
| `tests/test_simulation.py` | 30 |
| `tests/test_validator.py` | 35 |

---

## 9. Results

No conclusions here; those are in the report.

**Baseline** (`results/baseline.md`):

| Scenario | Incidents | Handled | Deadlines met | Critical on time | Weighted missed | Avg response | 1-skill on time | 2-skill on time | Unhandled at end | Overtime | Team sizes | Moves | Validator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scenario1 | 420 | 414 | 39.5% | 8/63 | 978 | 2403.4 s | 127 / 239 | 39 / 181 | 6 | 40099.4 s | 390 x size 1, 24 x size 2 | 0 | 0 errors, 254 warnings |
| small | 7 | 7 | 28.6% | 1/2 | 24 | 112.8 s | - | - | - | - | - | 0 | 0 errors, 5 warnings |
| medium | 12 | 12 | 91.7% | 6/6 | 4 | 34.6 s | - | - | - | - | - | 0 | 0 errors, 1 warnings |
| large | 20 | 20 | 65.0% | 5/8 | 36 | 1319.2 s | - | - | - | - | - | 0 | 0 errors, 7 warnings |

**Forecast quality** (`results/forecast_eval.md`):

*Validation days (seed 42) (24 days, 127 samples per day)*

| Forecaster | MSE | Hit rate Ambulance | Hit rate FireTruck | Hit rate PoliceUnit | Hit rate mean |
|---|---|---|---|---|---|
| tod | 19.4046 | 17.1% | 19.8% | 19.5% | 18.8% |
| persistence | 23.9483 | 53.9% | 47.0% | 49.8% | 50.2% |
| linear | 9.1309 | 87.2% | 55.7% | 69.0% | 70.6% |
| mlp | 3.9032 | 92.3% | 75.1% | 87.9% | 85.1% |


*Evaluation days (seed 73) (10 days, 127 samples per day)*

| Forecaster | MSE | Hit rate Ambulance | Hit rate FireTruck | Hit rate PoliceUnit | Hit rate mean |
|---|---|---|---|---|---|
| tod | 19.5570 | 12.9% | 17.8% | 16.4% | 15.7% |
| persistence | 24.6850 | 53.7% | 48.0% | 49.2% | 50.3% |
| linear | 9.5778 | 83.9% | 52.8% | 67.4% | 68.0% |
| mlp | 4.2792 | 92.8% | 74.9% | 87.6% | 85.1% |

**Frozen evaluation** (`results/eval.md`):

*Per policy: mean ± standard deviation over days*

| Policy | Deadlines met % | Critical on time % | Weighted missed | Avg response (s) | Unhandled | Overtime (s) | Moves | Move time (s) | Moves cut by a dispatch |
|---|---|---|---|---|---|---|---|---|---|
| csp+none | 48.4 ± 7.5 | 20.1 ± 8.8 | 814.2 ± 156.4 | 2045.7 ± 491.4 | 5.8 ± 5.6 | 39047.7 ± 10954.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| greedy+none | 37.5 ± 8.2 | 15.2 ± 7.8 | 938.4 ± 170.8 | 2490.8 ± 659.8 | 12.0 ± 12.0 | 49444.5 ± 6142.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| csp+tod | 49.9 ± 7.1 | 22.1 ± 11.0 | 789.9 ± 145.8 | 1978.6 ± 472.3 | 6.4 ± 7.9 | 37277.3 ± 6926.3 | 219.5 ± 34.0 | 88171.5 ± 14465.1 | 53.1 ± 8.8 |
| csp+persistence | 51.9 ± 6.9 | 25.6 ± 8.1 | 757.0 ± 152.0 | 1878.2 ± 345.7 | 4.0 ± 5.1 | 40847.1 ± 11190.6 | 175.8 ± 23.3 | 74870.5 ± 11006.5 | 47.9 ± 4.8 |
| csp+linear | 52.3 ± 6.9 | 27.6 ± 9.3 | 747.9 ± 156.9 | 1843.8 ± 336.9 | 4.4 ± 4.4 | 38346.0 ± 6062.4 | 248.2 ± 32.6 | 101836.3 ± 13724.3 | 57.0 ± 7.1 |
| csp+mlp | 51.9 ± 7.0 | 26.6 ± 8.4 | 753.8 ± 153.0 | 1833.3 ± 325.5 | 4.7 ± 4.9 | 36365.5 ± 7951.5 | 219.5 ± 22.8 | 92344.7 ± 11056.2 | 46.1 ± 3.6 |


*Paired comparisons (same days): mean difference A - B and days better / equal / worse for A*

| A | B | deadlines_met_pct (mean diff; b/e/w) | critical_on_time_pct (mean diff; b/e/w) | weighted_missed (mean diff; b/e/w) |
|---|---|---|---|---|
| greedy+none | csp+none | -10.89; 0/0/10 | -4.96; 0/2/8 | +124.20; 0/0/10 |
| csp+tod | csp+none | +1.50; 5/0/5 | +2.00; 6/1/3 | -24.30; 7/0/3 |
| csp+persistence | csp+none | +3.55; 9/0/1 | +5.51; 8/1/1 | -57.20; 10/0/0 |
| csp+linear | csp+none | +3.92; 9/0/1 | +7.46; 8/0/2 | -66.30; 10/0/0 |
| csp+mlp | csp+none | +3.57; 9/0/1 | +6.43; 8/1/1 | -60.40; 9/0/1 |
| csp+mlp | csp+tod | +2.07; 7/0/3 | +4.44; 6/2/2 | -36.10; 7/0/3 |
| csp+mlp | csp+persistence | +0.02; 5/1/4 | +0.93; 6/1/3 | -3.20; 6/1/3 |

The same evaluation at demand scale 0.7 is in `results/eval_scale07.md`.

---

## 10. Known limitations (by design)

- **Expected, not real, times.** As in A1, plans are optimal for expected travel times; road states
  and traffic do not change during the day.
- **No pre-emption or re-planning.** A committed responder cannot be taken back for a more urgent
  incident.
- **Fixed job order.** When two incidents of one round compete for a responder, MRV fixes which job it
  does first, so the CSP can miss a better plan (A1 limitation; measured in `tests/test_allocation.py`).
- **Coarse districts.** Six grid cells. Demand inside a district is not modelled.
- **Forecast ≠ outcome.** The network is trained to predict demand, not to minimise lateness. A better
  forecast does not guarantee better deadlines.
- **Limited evaluation.** 10 evaluation days; see the report for the spread and the paired
  comparison.

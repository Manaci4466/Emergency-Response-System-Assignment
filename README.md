<!-- TARGET README for Assignment 2. It describes the system as planned in CLAUDE.md.
     Phase 8 makes it match the code exactly: remove anything that was not built, and fill every
     <...> placeholder ONLY with numbers copied from files in results/. Delete this comment then. -->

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
| Constraint-based allocation | `src/allocation.py` | CSP over *teams*: backtracking + MRV + forward checking + branch and bound, now duty-aware |
| Deep learning | `src/mlp.py`, `src/train_forecaster.py` | MLP demand forecaster, trained with backpropagation and early stopping |

The design, results and reflection are in the report (`docs/a1/report.pdf`, written from `report.md`).
This README is enough to install, run, reproduce and understand the code.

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

**Generate the example day and run it** (writes to `output/Scenario1/`):

```bash
python generator/incident_generator.py --seed 42 --output data/Quickstart/Scenario1
python run.py data/Quickstart/Scenario1
```

The same day, released directly by the generator instead of read from the CSV, gives the identical
plan:

```bash
python run.py --generate --seed 42 --split training --day 0
```

Expected console output: `<copy from your own run in Phase 8>`.

**Options:**

| Option | Default | Meaning |
|---|---|---|
| `--out DIR` | `output/<scenario name>` | Where `plan.json`, `moves.json` and `statistics.txt` are written |
| `--policy csp\|greedy` | `csp` | The CSP allocator, or the greedy baseline |
| `--reposition none\|tod\|persistence\|mlp` | `none` | Where idle responders wait: stay put (baseline), or follow a forecast (section 5) |
| `--tick S` | `1` | How often (s) new incidents are released and pending incidents are retried |
| `--reposition-interval S` | `300` | How often (s) idle responders are repositioned |
| `--max-move S` | `900` | Repositioning trips longer than this are not made |
| `--tau T` | `0.5` | A road is unusable if P(Blocked) ≥ T |
| `--unobserved-traffic M` | `1.0` | Traffic multiplier for roads without traffic observations (≥ 1) |
| `--node-limit N` | `100000` | CSP search nodes per round |
| `--generate --seed --split --day` | | Release incidents from the generator instead of a folder |

**Tests:**

```bash
pytest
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
  `incidents.csv`. `data/Scenarios/splits.csv` maps each folder to its split.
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
  previous incident, or the waiting node it was moved to.

### moves.json

The repositioning trips of idle responders: `{responder_id, path, time, arrival}`. This list is
empty for `--reposition none`.

### statistics.txt

It starts with the four Assignment 1 statistics in the same format and with the same definitions:
incidents handled, responders used, average response time, and deadlines met (over **all**
incidents). Then it adds:

- deadlines met for one-skill and for two-skill incidents;
- a per-priority breakdown and the priority-weighted number of missed incidents;
- incidents still unhandled at the end of the day;
- overtime (work done after a shift ended);
- team sizes;
- the number of repositioning moves and their total travel time.

Definitions:

- **Response time** = team arrival − incident timestamp, where team arrival = the arrival of the last
  team member that is needed (all skills on scene).
- **On time** = team arrival ≤ deadline (an absolute time).
- All times are **expected** times under the model (Bayesian road status + HMM traffic), as in A1.

### results/

These are the files the report uses, all written by scripts:

| File | Contents |
|---|---|
| `baseline.md` and `baseline/` | The adapted A1 model without learning |
| `forecast_training.csv` | Training and validation loss per epoch |
| `forecast_eval.md` | Forecast accuracy of the four forecasters on validation and evaluation days |
| `eval_per_day.csv` and `eval.md` | Evaluation per day and per policy, with paired differences against the baseline |

---

## 5. How it works

```
road_reports + road_probabilities ─► Bayes net ─┐
observed_traffic + traffic_probabilities ─► HMM ┼─► cost model ─► A* routes (cached for the day)
city_graph ─────────────────────────────────────┘                        │
                                                                         ▼
generator / incidents.csv ─► release_until(t) ─► pending pool ─► CSP over teams (duty-aware) ─► plan.json
responders + shifts.csv ───────────────────────────────────────────────┘         │
released incidents ─► features ─► MLP forecast ─► repositioning of idle units ─► moves.json
                                              statistics.txt + independent validator
```

1. **Road and traffic models** (`bayes.py`, `hmm.py`, `cost_model.py`): unchanged from A1. Edge costs
   are computed once per day, so A\* results are cached for the whole simulation.
2. **Duty** (`duty.py`): a responder is on duty inside a shift [start, end). A job may only *start*
   while the responder is on duty. It may run past the end of the shift, and that time is counted as
   overtime. When a new shift starts, the responder is at its base.
3. **Teams** (`allocation.py`): for an incident with skills K, the candidate teams are the minimal sets
   of eligible responders whose capabilities cover K (no member that adds no skill). The team arrives
   when its last member arrives, and every member stays until the work is done.
4. **CSP** (`allocation.py`): one round per tick with pending incidents. Variables = pending incidents.
   Values = candidate teams. Constraints: capability (coverage), duty, reachability, one job at a time
   (queueing allowed). Deadlines are soft. The objective is lexicographic: (priority-weighted late,
   total response time, total team size). Search uses backtracking, MRV, forward checking, and branch
   and bound.
5. **Releases** (`incident_source.py`, `simulator.py`): every tick the simulator calls
   `release_until(t)` on the generator or on a CSV replay that follows the same rule. Released
   incidents join a pending pool and are dispatched in the same second if possible. Otherwise they are
   retried every tick. Assignments are committed immediately.
6. **Forecaster** (`districts.py`, `features.py`, `mlp.py`, `train_forecaster.py`): the city is split
   into a 3 × 2 grid of districts. Each skill counts as demand for the vehicle type that holds it most
   often.
   - Input (80 values): recent demand per (district, vehicle type) over the last 15, 30, 60 and
     120 min, plus clock-time features. It uses only released incidents.
   - Output (18 values): expected demand per (district, vehicle type) in the next 60 min.
   - Network: 80 → H (ReLU) → 18, trained by mini-batch gradient descent on 0.5 · MSE with
     backpropagation. The inputs are standardised on training days. Early stopping uses validation
     days.
7. **Repositioning** (`reposition.py`): every 300 s, the idle on-duty responders of each vehicle type
   are spread over the districts in proportion to that type's forecast demand. A responder moves to
   the most central node (the waiting node) of its target district only when the trip takes at most
   900 s. The policies `tod` (time-of-day average) and `persistence` (last hour) use the same rule with
   a non-learned forecast, which separates the value of *learning* from the value of *moving*.

---

## 6. Design decisions

| # | Decision | Choice |
|---|---|---|
| A1 | Road status, traffic, routing, soft deadlines, weights | Unchanged from Assignment 1 (`docs/a1/README_a1.md`, section 5) |
| D1 | Multi-skill incident | A team covers all skills; team arrival = the last needed arrival; on time iff ≤ deadline |
| D2 | Team size | Minimal covers only; size ≤ number of required skills |
| D3 | CSP objective | (priority-weighted late, total response time, total team size), lexicographic |
| D4 | On duty vs free | A job may only start on duty; overtime allowed and reported |
| D5 | Shift change | The responder is at its base when its next shift starts |
| D6 | Releases | Polled every 1 s; unassignable incidents stay pending and are retried |
| D7 | Commitment | Immediate, with no pre-emption |
| D8 | Route costs | Static for the day; A\* results cached |
| D9 | Districts | A 3 × 2 grid over the city's bounding box; the waiting node is the most central node |
| D10 | Learning decision | The forecast moves idle units every 300 s; no trips over 900 s; baseline = stay put |
| D11 | Data | Seed 42: 96 training + 24 validation days; seed 73: 10 evaluation days; scale 1.0 |
| D12 | No leakage | Released incidents + public data only; fitted on training days; frozen for evaluation |

---

## 7. Repository layout

| Path | Contents |
|---|---|
| `run.py` | Entry point (section 1) |
| `generator/` | Provided package, unchanged |
| `src/data_loader.py` | Reads and checks a scenario folder or the city (now with skills and shifts) |
| `src/duty.py` | On-duty checks |
| `src/bayes.py`, `hmm.py`, `cost_model.py`, `search.py` | A1 models, unchanged |
| `src/allocation.py` | Teams, duty-aware CSP and greedy baseline, route cache |
| `src/incident_source.py` | Generator and CSV release sources |
| `src/simulator.py` | Online simulation: releases, pending pool, repositioning hook |
| `src/statistics.py` | Statistics and the `statistics.txt` text |
| `src/validator.py` | Independent plan validator (imports no planner code) |
| `src/districts.py`, `features.py`, `mlp.py`, `train_forecaster.py`, `forecasters.py` | Deep learning component |
| `src/reposition.py` | Repositioning rule |
| `src/evaluate.py` | Frozen evaluation on held-out days |
| `src/experiments.py` | A1 sensitivity analysis and Monte Carlo |
| `models/forecaster.json` | The trained, frozen model |
| `results/` | Outputs used in the report |
| `tests/` | One test file per module |
| `docs/a1/` | Assignment 1 report, README, prompt log and CLAUDE.md |
| `report.md`, `PROMPTS.md`, `CLAUDE.md` | Report source, LLM prompt log, instructions given to the coding assistant |

---

## 8. Testing

- **Regression:** the A1 scenarios give exactly the A1 results (single skill, no shifts).
- **Exactness:** the CSP equals a brute force over all team combinations on small multi-skill rounds.
- **Rules:** off-duty responders are never dispatched; a job may overrun a shift; a responder starts a
  new shift at its base; no team contains a member that adds no skill.
- **Releases:** CSV replay and the generator give the same plan; changing incidents after time T
  never changes an assignment that starts before T (no clairvoyance).
- **Validator fault injection:** a missing skill, an off-duty start, a start before the timestamp,
  overlapping activities, a wrong path start after a shift or a move, a broken path, and a statistics
  mismatch are each caught with the expected error.
- **Learning:**
  - gradients match finite differences;
  - features never change when a future incident is added;
  - the scaler is fitted on training days only;
  - training is deterministic for a fixed seed;
  - the model file is byte-identical before and after an evaluation run.

Number of tests: `<fill in Phase 8>`.

---

## 9. Results

`<Phase 8: copy the tables from results/forecast_eval.md and results/eval.md, with the file names.
No conclusions here; those are in the report.>`

---

## 10. Known limitations (by design)

- **Expected, not real, times.** As in A1, plans are optimal for expected travel times; road states
  and traffic do not change during the day.
- **No pre-emption or re-planning.** A committed responder cannot be taken back for a more urgent
  incident. A scarce two-skill responder (for example R5 or R10) can therefore be used for routine
  work just before a critical incident that only it could serve alone.
- **Moves are not interruptible.** A responder that is repositioning finishes its trip before it can
  start a job.
- **Coarse districts.** Six grid cells. Demand inside a district is not modelled.
- **Forecast ≠ outcome.** The network is trained to predict demand, not to minimise lateness. A better
  forecast does not guarantee better deadlines.
- **Limited evaluation.** 10 evaluation days; see the report for the spread and the paired
  comparison.

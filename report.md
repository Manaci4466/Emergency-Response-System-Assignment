# Emergency Response System: Multiple Skills, Shifts and Learning

<!-- TITLE PAGE (does not count toward the 4 content pages)
     - Your name, course (Artificial Intelligence practicum, UAntwerpen), Assignment 2, date 11/12/2026
     - The GitHub link, big and visible: **Repository: https://github.com/<you>/<repo>** (tag a2-submission)
     - Check that both graders are still collaborators on the repo before you submit. -->

Manasseh Ophalfens · Artificial Intelligence practicum, Universiteit Antwerpen · Assignment 2 ·
11 December 2026

**Repository:** https://github.com/Manaci4466/Emergency-Response-System-Assignment (tag `a2-submission`)

<!-- HOW TO USE THIS SKELETON
     - Limit: 4 content pages + 1 extra page for the LLM disclosure. Budgets below assume about
       450 words per page with tables. Check the page count in the PDF, not here.
     - The report is the basis of the defence. Write only what you can explain without notes.
     - Every number must come from a file in results/ that you regenerated yourself. Write the file
       name in brackets after a table, e.g. (results/eval.md).
     - Keep three things visibly apart: IMPLEMENTED (what the code does), OBSERVED (what you measured),
       PROPOSED (what you would do). The assignment grades this distinction.
     - Write the testing, the observations and the reflection yourself. An LLM may polish your
       language only: check every revision for new claims or removed limitations, and disclose it.
     - Delete every comment before exporting. -->

## 1. Changes to the original model

<!-- BUDGET: about 1.3 pages (about 550 words + 1 table).

     OPENING (2-3 sentences): the problem in one line, plus the "before" evidence.
       Run the tagged A1 code on data/Quickstart/Scenario1 and save the console output as
       results/a1_before.txt. Expected pattern (verify it yourself): only part of the incidents handled,
       ALL two-skill incidents dropped (string comparison), many off-duty starts, and the A1 validator
       still reports 0 errors. Say why the validator missed it: it never knew these rules.

     WHAT STAYED THE SAME (1 short paragraph): Bayes net, HMM, cost model, A*, the CSP structure, the
       online commit policy, soft deadlines and priority weights, the output format. One sentence on WHY
       they still apply: the road and traffic inputs are unchanged.

     WHAT CHANGED: a TABLE, one row per component:
       Component | A1 | A2 change | Effect on other components
       - data_loader   : one skill string            -> skill sets, shifts.csv, load_city
       - duty (new)    : -                           -> on duty [start, end) vs free
       - allocation    : responder per incident      -> minimal-cover teams, duty-aware options,
                                                        objective + team size, route cache per day
       - simulator     : rounds per CSV timestamp    -> release_until every tick, pending pool, reposition hook
       - statistics    : 4 stats + extras            -> + per skill count, overtime, team sizes, moves
       - validator     : A1 rules                    -> coverage, duty, moves, shift-change path starts
       Keep each cell to about 10 words.

     THEN ONE PARAGRAPH EACH (theory -> where in the code -> assumption -> consequence):
       1. Multiple skills (D1, D2): team = minimal cover; team arrival = max of member arrivals (all skills
          on scene); every member busy until the work ends. Why the CSP's lower bound is still valid.
          Data fact worth one sentence: every generated incident COULD be covered by one on-duty
          responder at release, so teams are an option the CSP weighs, not a necessity.
       2. Shifts (D4, D5): on duty is not the same as free; a job may only start on duty but may overrun
          (overtime is reported, not forbidden). Why you chose this and what it costs.
       3. Releases (D6): release_until(t) every second; the pending pool; why this cannot see the future;
          why tick = 1 s reproduces A1 exactly.
       4. Interactions: duty shapes the CSP domains; teams change the objective; the pending pool
          changes what each CSP round sees; the validator re-implements duty independently.

     TESTED INDEPENDENTLY OF LEARNING (3-4 lines or a mini-table, from YOUR test output):
       golden test (A1 scenarios unchanged), CSP == brute force over teams, CSV replay == generator,
       no-clairvoyance test, validator fault injection (list the fault types), baseline numbers
       (results/baseline.md). -->

<!-- Part 1 text: the student's own answers (Prompt 16), corrected and refined by Claude Code
     without new claims; every number is from the file named in brackets. -->

**Before.** My Assignment 1 code compared the required skill as one string, so an incident needing
"Medical emergency;Rescue" never matched any responder: on the example day it handled 239 of 420
incidents and dropped all 181 two-skill incidents. It also ignored shifts, so 81 of its 239 jobs
started while the responder was off duty. The old validator still reported 0 errors, because it
only checked the A1 rules and did not know about skill sets or shifts (results/a1_before.txt).

**What stayed the same.** The road and traffic inputs have the same form and meaning as in A1; what
changed are the incidents, the skills and the shifts. So the Bayes net, the HMM, the cost model, A*,
the CSP structure (backtracking, MRV, forward checking, branch and bound) and the commit policy are
unchanged, and the A1 scenarios still give exactly the A1 results (28.6 / 91.7 / 65.0%).

| Component | A1 | A2 change |
|---|---|---|
| data_loader | one skill string | skill sets, optional shifts.csv, load_city |
| duty (new) | – | on duty = inside a shift [start, end); separate from free |
| allocation | one responder per incident | minimal-cover teams, duty-aware options, objective + team size, one route cache per day |
| simulator | one round per CSV timestamp | release_until every second, pending pool, reposition hook |
| statistics | 4 statistics + details | + per skill count, overtime, team sizes, moves, round counts |
| validator | A1 rules | skill cover, duty, next-shift rule, path starts after shift changes and moves |

**Teams and D3.** A team is a minimal set of on-duty responders that together have all skills:
every member adds a skill the others lack. It arrives when its last member arrives. The objective ranks lateness first and team size before
response time: a second unit stays busy for the whole job, so if one unit is already on time, the
second one should stay free for the next incident. On 5 training days this order met 48.2% of the
deadlines against 36.6% for the A1 order, and it was best on every day
(results/diagnostics/d3_objective.md).

**Shifts (D4, D5).** A job may only start while the responder is on duty, but it may run past the
end of the shift. If that were forbidden, no responder could take a job near the end of its shift
and they would stand idle exactly then; the price is overtime (40099 s on the example day,
results/baseline/Scenario1/statistics.txt). At the start of a new shift a responder leaves from its
base.

**Releases.** The planner only sees incidents that release_until(t) has released, checked every
second; all A1 timestamps are whole seconds, so this gives exactly the A1 rounds. Incidents that
cannot be assigned yet wait in a pending pool and are retried after a new release, when a responder
becomes free or when a shift starts.

**Interactions.** Duty decides which responders can be CSP values; teams change the objective (team
size is the second key); the pending pool changes which incidents each CSP round sees. Repositioning
(Part 2) acts only through the simulator hook and uses the same location rule as dispatch, and the
validator checks all of it independently.

**Why the score dropped.** Deadlines met fell from 55.0% to 39.5% because the rules are stricter:
single-skill incidents on time rise from 53.1% to 82.8% without shifts, 89.1% without the two-skill
incidents and 96.7% (= A1) without both, so both matter, the two-skill work slightly more
(results/diagnostics/attribution.md).

**Tests.** The A1 scenarios are reproduced byte for byte; the CSP equals a brute force on the 12 of
20 random rounds without a shared responder; replaying the CSV and asking the generator give the
same plan; changing future incidents never changes earlier assignments; and the new validator
catches 8 injected fault types, including an off-duty start, which the old validator could not see
(tests/; results/baseline.md: 0 errors). It also caught a real bug: the first repositioning version
moved units from their last job after a shift change instead of from their base, giving 30–33
path-start errors per policy until both used one location rule.

## 2. Deep learning: demand forecast for waiting locations

<!-- BUDGET: about 1.9 pages (about 800 words + 2 tables + 1 small loss-curve figure).

     2.1 LEARNING PROBLEM AND WHY (about 150 words)
       - The decision: where an idle, on-duty responder waits (never who gets assigned).
       - Why it matters here (verify, then cite): each vehicle type has bases in only 3 of the 6
         districts; the hot district differs per day, so a fixed rule or a time-of-day average cannot
         know where to wait, while recent calls can reveal it.
       - Why DL and not RL: one sentence on the cost of RL (reward design, many simulated days) and
         one on what DL lets you measure (forecast quality AND system effect).

     2.2 METHOD (about 250 words): use exact numbers from models/forecaster.json.
       - Inputs: 80 features (what they are; released incidents only).
       - Outputs: 18 values (district x vehicle type, next 60 min).
       - Network: 80 -> H ReLU -> 18 linear; loss 0.5*MSE; backpropagation; mini-batch gradient descent;
         He initialisation. One formula at most (the weight update), in your own notation.
       - Training: number of samples and days per split; standardisation on training days only; early
         stopping (best epoch X of Y); grid search on validation loss -> chosen H and learning rate.
       - Integration: every 300 s -> forecast -> proportional targets per district -> idle units move to
         waiting nodes (max 900 s). What stays FIXED during evaluation: weights, scaler, features,
         hyperparameters, rule parameters, evaluation days (seed 73).
       - Checks that the implementation is right: gradient check, leakage test, determinism, frozen file.
       FIGURE: train vs validation loss per epoch (results/forecast_training.csv); mark the best epoch.

     2.3 EVALUATION PROCEDURE (about 100 words)
       - Baseline = adapted model with no repositioning (Part 1). Same days, same seeds, same settings for
         all policies; paired per day.
       - Why tod and persistence are included: they separate "moving helps" from "learning helps".
       - Why evaluation days are separate from validation days.

     2.4 RESULTS (2 tables, 1-2 sentences of interpretation under each)
       TABLE A: forecast quality (results/forecast_eval.md, evaluation days):
         Forecaster | MSE | hottest-district hit rate (per vehicle type or mean)
       TABLE B: system effect (results/eval.md):
         Policy | deadlines met % (mean ± sd) | Critical on time % | weighted missed | avg response (s)
         | moves / move time | paired diff vs baseline (days better/equal/worse)
       INTERPRET ONLY WHAT YOU SEE:
         - Does a better forecast give a better plan? Compare the forecast ranking with the system ranking.
         - Trade-offs between measures (e.g. Critical on time vs average response, moves vs overtime).
         - Alternative explanations for any difference: moving per se (tod/persistence), randomness across
           10 days (look at the spread and the paired counts), effects at block boundaries.
         - If the effect is small or negative, say so plainly and give the most likely reason from YOUR
           observations (e.g. a dispatch has to queue behind a move, or idle units are rare during surges).

     2.5 LIMITATIONS AND UNSUCCESSFUL BEHAVIOUR (about 100 words)
       Only things you observed or can argue from the design: the forecast is trained for accuracy, not
       for lateness; moves cannot be interrupted; coarse districts; 10 evaluation days; anything that
       went wrong during the build (e.g. overfitting before early stopping). -->

**Why this problem.** The learned component decides only where idle, on-duty units wait, never who
is sent. Each vehicle type has bases in only 3 of the 6 districts (tests/test_districts.py), the
busiest district changes from day to day (each district is the busiest on 9–23 of the 96 training
days, results/diagnostics/hot_district.md), and few units are idle at a time (on average 1.7
ambulances, 1.3 fire trucks and 3.9 police units, results/diagnostics/idle_capacity.md). Recent
calls can show where demand is today; a fixed rule cannot. I chose deep learning over RL because a
forecaster can be trained and checked on its own (forecast error) before it is used in the planner,
while RL would need a reward design and many simulated days.

**Forecaster.** A numpy MLP (80 inputs → 64 ReLU units → 18 outputs), trained with the quadratic
loss, backpropagation and mini-batch gradient descent (batch 64, He initialisation, seed 2026).
Inputs: released incidents per district and vehicle type over the last 15–120 min, plus the clock;
target: the next hour's counts. One sample every 300 s gives 12,192 training and 3,048 validation
samples. The scaler was fitted on the 96 training days; the grid H ∈ {16, 32, 64} × learning rate ∈
{0.01, 0.003} was decided on the 24 validation days with early stopping (patience 20): H 64, rate
0.01, best epoch 365 of 385; two settings with rate 0.003 reached the 1000-epoch cap
(models/forecaster.json). On the validation days the MSE was 3.90 vs 9.13 (linear), 19.40 (time of
day) and 23.95 (persistence), and the busiest district was predicted correctly in 85.1 / 70.6 / 18.8 /
50.2% of the samples. These numbers are optimistic, because the same days chose the settings; on the
unseen evaluation days the MSE was 4.28 / 9.58 / 19.56 / 24.69 and the hit rate 85.1 / 68.0 / 15.7 /
50.3% (results/forecast_eval.md). The MLP's hit rate is 85.1% on both sets, so choosing the settings
on the validation days did not overfit them.

**Checks.** Tests confirm the gradients (finite differences), no leakage (future incidents never
change the features, training-only scaler) and a frozen model file.

**Repositioning.** Every 300 s, per vehicle type, idle on-duty units are spread over the six districts
in proportion to the forecast; units already where they are needed stay, the others drive to a
waiting node if the trip is at most 900 s. A dispatch during a move starts from the next node, so a
move delays a response by at most one road. All four forecasts use this same rule.

**Evaluation.** Fixed for every policy: the frozen model file, the 10 evaluation days (seed 73), the
CSP, tick 1 s, tau 0.5, the 300 s interval and the 900 s move limit; comparisons are paired per day.

**Results** (10 evaluation days, mean ± sd; results/eval.md):

| Policy | Deadlines met % | Critical on time % | Weighted missed | Avg response (s) | Moves |
|---|---|---|---|---|---|
| csp+none | 48.4 ± 7.5 | 20.1 ± 8.8 | 814.2 ± 156.4 | 2045.7 ± 491.4 | 0 |
| greedy+none | 37.5 ± 8.2 | 15.2 ± 7.8 | 938.4 ± 170.8 | 2490.8 ± 659.8 | 0 |
| csp+tod | 49.9 ± 7.1 | 22.1 ± 11.0 | 789.9 ± 145.8 | 1978.6 ± 472.3 | 219.5 |
| csp+persistence | 51.9 ± 6.9 | 25.6 ± 8.1 | 757.0 ± 152.0 | 1878.2 ± 345.7 | 175.8 |
| csp+linear | 52.3 ± 6.9 | 27.6 ± 9.3 | 747.9 ± 156.9 | 1843.8 ± 336.9 | 248.2 |
| csp+mlp | 51.9 ± 7.0 | 26.6 ± 8.4 | 753.8 ± 153.0 | 1833.3 ± 325.5 | 219.5 |

Paired per day, MLP minus the other policy (mean difference; days better / equal / worse for MLP):

| MLP vs | Deadlines met | Critical on time | Weighted missed |
|---|---|---|---|
| none | +3.57; 9/0/1 | +6.43; 8/1/1 | −60.40; 9/0/1 |
| time of day | +2.07; 7/0/3 | +4.44; 6/2/2 | −36.10; 7/0/3 |
| persistence | +0.02; 5/1/4 | +0.93; 6/1/3 | −3.20; 6/1/3 |

**What the results show.** Moving idle units helps: every forecast policy beats staying put, and
the MLP gains 3.6 points of deadlines met on 9 of 10 days (Critical +6.4). A better forecast does not
give a proportionally better plan. Time of day, the worst forecast, gains least (+1.5, 5/5 days), and
the MLP beats it on 7 days. But persistence, linear and MLP end within 0.4 points of each other, and
MLP vs persistence is a tie (5/1/4 days) despite a much better hit rate. A likely reason is that only
1–4 units per type are idle at a time, which limits what any forecast can change. The day-to-day
spread (±7 points) is larger than these differences. Allocation matters more: greedy loses 10.9
points on all 10 days.

**Limitations.** The forecaster is trained to predict demand, not to reduce lateness; there are only
10 evaluation days; times are expected, not real; committed jobs are never re-planned, and MRV fixes a
shared responder's job order; the six districts are coarse.

## 3. Further improvements

1. **Re-planning.** Allocation had the largest effect (CSP vs greedy +10.9 points), so the next gain
   is there: re-solve the CSP over uncommitted and travelling units when a Critical incident is
   released. No new data is needed; the simulator, allocation (pre-emption), validator and statistics
   change. Test: the same paired evaluation, Critical on time first.
2. **Decision-aware learning.** A better forecast did not help beyond persistence, so learn the
   decision instead: train on simulated training days to place units by expected weighted lateness
   rather than demand counts. This needs simulated outcomes per training day; train_forecaster and
   reposition change. Test: paired against csp+mlp.
3. **Reinforcement learning for waiting places.** Tabular or approximate Q-learning with the forecast
   in the state and reward = minus the weighted lateness of the next hour. It needs many simulated
   days and a reward design; reposition and the simulator change. Test: the same frozen evaluation.

---

## LLM disclosure (extra page)

<!-- ONE page. Copy from PROMPTS.md:
     1. Tools and models with VERSIONS: Claude chat (Claude Opus 5.5) for planning, data checks, phase
        reviews and report feedback; Claude Code in PyCharm (model from /model) for implementation.
        Any LLM polishing of the report: say so, and say which parts.
     2. First substantive prompt for this assignment, EXACTLY as sent (PROMPTS.md, Prompt 1).
     3. How you used it: build plan with phases; one prompt per phase; you reviewed each phase.
     4. How you checked generated code, explanations and claims: tests per phase, golden A1 test,
        brute force, gradient check, rerunning every number yourself, reading the code; and at least one
        concrete case where the LLM output was wrong or incomplete and how you caught it (log these in
        PROMPTS.md when they happen).
     5. One sentence: all reported tests and results were run and inspected by you. -->

**Tools and models.** Claude chat (claude.ai, Claude Opus 5.5): planning, data checks, phase
reviews, report feedback. Claude Code in PyCharm (Claude Opus 5.5): implementing the phases, running
tests and scripts. Report text: Part 1 was written from my own answers and corrected by Claude Code;
the Part 2 method paragraphs, the results interpretation, the limitations and Part 3 were modified with feedback
by Claude Code from the result files at my request; I checked every claim against the files cited.

**First prompt** (Claude chat, word for word): "Okay this is the next assignment: I need you to make a
plan I can use to refactor my code. Also base my operating procedure based on what I did before. So
what I mean generate a second CLAUDE.md but version 2, PROMPTS.md but version 2, create README
version 2 and at the create a second report version 2. I need you basically to create me a concrete
plan to use in Claude Code in Pycharm like before!"

**How I checked.** One phase at a time; pytest after every phase (golden A1 test, brute force,
gradient check, leakage tests, validator fault injection, mutation sweep); every number in this
report comes from a file in results/ that I regenerated.

**Decisions I changed and LLM output I corrected** (the decisions are mine; who suggested what is
marked; all other cases are in PROMPTS.md):

- D3 (Prompts 3, 10): after Claude Code's review I put team size before response time, so one unit
  on time leaves the second free for the next incident. Claude chat later suspected this hurt; I
  tested 4 objectives on 5 training days and the order was best on every day, so I kept it.
- D5 (Prompts 3–4): the 1131 s bound came from Claude chat; Claude Code corrected it to 1350 s and
  2400 s. Claude chat then proposed a constraint instead of an assertion; I accepted it.
- CSP vs brute force (Prompt 6): 5 of 20 rounds differed. I kept MRV (the documented A1 limitation)
  instead of Claude Code's exhaustive-order alternative; the test reports the gap.
- Golden test (Prompt 8): Claude Code reported the A1 golden test as done when it had only compared
  files by hand; it added the real test after my question.
- Known value (Prompt 17): Claude chat said validation loss rises after about 50 epochs; my Phase 5
  grid gave best epochs of 365–892 (and two runs that hit the 1000-epoch cap).
- Repositioning (Prompt 18): Claude Code's first version gave 30–33 path-start errors per policy in
  the independent validator (wrong location after a shift change); fixed with one shared rule.
- Score drop (Prompts 8, 10): Claude Code blamed the drop mainly on off-duty starts; my attribution
  run showed that shifts and two-skill demand both matter.

All reported tests and results were run and inspected by me.

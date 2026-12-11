# Emergency Response System: Multiple Skills, Shifts and Learning

<!-- TITLE PAGE (does not count toward the 4 content pages)
     - Your name, course (Artificial Intelligence practicum, UAntwerpen), Assignment 2, date 11/12/2026
     - The GitHub link, big and visible: **Repository: https://github.com/<you>/<repo>** (tag a2-submission)
     - Check that both graders are still collaborators on the repo before you submit. -->

**Repository:** https://github.com/<you>/<repo> (tag `a2-submission`)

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

**Skills and shifts.** An incident now needs a set of skills, covered when the union of its team's
capabilities contains that set. Shifts are half-open intervals [start, end): being on duty is
checked separately from being free, and scenarios without a shift file keep everyone on duty, so the
A1 results are unchanged.

**Teams.** The CSP's values are now minimal teams of on-duty responders that together cover the
skills; a team arrives with its last member. Plans are ranked by weighted lateness, then team size,
then response time, so two units are never sent when one is on time. The A1 bound still holds:
extra jobs, duty and shift changes only delay or remove options.

**Releases.** The planner sees incidents only through release_until(t), polled every second;
unservable incidents wait in a pending pool, retried when a responder frees up or a shift starts. On
a generated day only 4 of 456 rounds had two incidents competing for one responder, the only case
where the CSP's fixed job order can miss a better plan.

**Validator.** It recomputes each plan from the raw files without planner code: team arrival = last
member, skill cover, duty, the next-shift rule, path starts, overlaps and statistics. Eight injected
faults are each caught with exactly the expected error; the frozen baseline (39.5% deadlines met,
results/baseline.md) has none.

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

## 3. Further improvements

<!-- BUDGET: about 0.8 page (about 350 words). Pick THREE. For EACH, in 3-4 sentences:
       why it would help (link to an observation from Part 2) -> what extra data it needs -> which
       components and interactions change -> how you would test it (which metric, which comparison).
     Candidates (choose the ones your results support):
       a. Reserve scarce multi-skill responders (e.g. R5/R10 for Medical emergency + Rescue): a penalty in
          the CSP objective for using a scarce coverer when an alternative is on time; or learn the
          penalty. Test: Critical on time for two-skill incidents, paired.
       b. RL for repositioning: tabular or approximate Q-learning, with the MLP forecast in the state and
          a reward of minus the weighted lateness in the next hour. Needs many simulated training days.
          Test: same frozen evaluation as Part 2.
       c. Re-planning / pre-emption: re-solve the CSP over uncommitted and travelling responders when a
          Critical incident is released. Changes D7, the validator and the statistics.
       d. Decision-aware training: train the forecaster on a loss closer to lateness, or predict
          uncertainty and position for the worst case.
       e. Time-varying roads: new reports during the day -> Bayes update, cache invalidation, re-routing.
     Keep "implemented" and "proposed" visibly separate: no result claims here. -->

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

**Decisions I changed and LLM output I corrected** (details in PROMPTS.md):
- D3 and D10 (Prompt 3): the LLM's review showed that response time before team size wastes scarce
  skills, and that queueing behind a move can add 900 s, so I reordered D3 and made moves
  interruptible.
- D5 (Prompts 3–4): the LLM corrected my numbers (longest trip 1350 s, not 1131 s; time_required up
  to 2400 s). I then replaced my "assert it never happens" with a real constraint, because a waiting
  team member can overrun.
- CSP vs brute force (Prompt 6): 5 of 20 rounds differed. I kept MRV, the documented A1 limitation,
  instead of the LLM's exhaustive-order alternative, and the test now reports the gap.
- Golden test (Prompt 8): the LLM had reported the A1 golden test as done, but it had only compared
  files by hand. It added the real test when I asked for the shared-round report.

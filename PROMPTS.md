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
| Claude Code in PyCharm (Claude subscription) | *(fill in: run `/model` in Claude Code)* | Implementing the phases in the repo, running tests and scripts |
| Report polishing | *(fill in if you use an LLM to polish your own text; say which parts)* | Language and clarity only; every revision checked for new claims |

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

## Prompt 2: Phase 0 kick-off (date time, Claude Code in PyCharm)

> *(paste the Phase 0 prompt exactly as you sent it)*

**Response:**
**What I did:**
**How I checked it:**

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

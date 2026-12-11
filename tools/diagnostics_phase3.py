"""@brief Phase 3 diagnostics (no planner change): objective variants, attribution, idle capacity.

Usage: python tools/diagnostics_phase3.py   -> results/diagnostics/{d3_objective, attribution,
                                                idle_capacity}.md (tables only) and the same on screen.

Data: the FIRST 5 TRAINING days of data/Scenarios (from splits.csv) and data/Quickstart/Scenario1.
data/Evaluation is never read.

Objective variants are made WITHOUT editing src/allocation.py: its source is copied, the three places
that build or compare the objective tuple are replaced by KEY(late, size, resp, n_teams) (each
replacement must match exactly once), and the copy is executed as a separate module. The simulator
then calls that copy instead of the real allocate for the duration of one run.
Idle capacity is recorded with the simulator's reposition hook, which returns the states unchanged.
"""
from __future__ import annotations

import csv
import sys
import types
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.simulator as simulator  # noqa: E402
from src.data_loader import ALWAYS_ON_DUTY, Scenario, load_scenario  # noqa: E402
from src.duty import on_duty  # noqa: E402
from src.statistics import compute_statistics  # noqa: E402

OUT = ROOT / "results" / "diagnostics"
SCENARIOS = ROOT / "data" / "Scenarios"
QUICKSTART = ROOT / "data" / "Quickstart" / "Scenario1"
MED_RESCUE = frozenset({"Medical emergency", "Rescue"})

Key = Callable[[float, int, float, int], tuple]
VARIANTS: dict[str, tuple[str, Key]] = {
    "A": ("(late, team size, response)  [current]", lambda l, s, r, n: (l, s, r)),
    "B": ("(late, response, team size)  [A1 order]", lambda l, s, r, n: (l, r, s)),
    "C": ("(late, response + 300 s per extra member)", lambda l, s, r, n: (l, r + 300 * (s - n), s)),
    "D": ("(late, response + 900 s per extra member)", lambda l, s, r, n: (l, r + 900 * (s - n), s)),
}

# Exact source replacements: (original text, replacement). n_teams = len(chosen).
PATCHES = [
    ("            if (late_w, size, resp) < best_obj:\n"
     "                best_obj = (late_w, size, resp)",
     "            if KEY(late_w, size, resp, len(chosen)) < best_obj:\n"
     "                best_obj = KEY(late_w, size, resp, len(chosen))"),
    ("        if prune and (bound, size, resp) >= best_obj:",
     "        if prune and KEY(bound, size, resp, len(chosen)) >= best_obj:"),
    ("    stats = AllocationStats(nodes, hit_limit, best_obj[0], best_obj[2], best_obj[1], shared)",
     "    stats = AllocationStats(nodes, hit_limit, best_obj[0], 0.0, 0, shared)  # not used here"),
]


def variant_allocate(name: str):
    """@brief A copy of src.allocation.allocate whose objective is VARIANTS[name].

    Every key is a lexicographic tuple whose components only grow along a branch (late weight,
    team size, response time and extra members never decrease), so the branch-and-bound test
    KEY(bound, size so far, response so far) >= best stays a valid lower bound.
    @param name Variant letter.
    @return The patched allocate function.
    """
    source = (ROOT / "src" / "allocation.py").read_text()
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise RuntimeError(f"patch target not found exactly once: {old[:60]!r}")
        source = source.replace(old, new)
    module = types.ModuleType(f"allocation_variant_{name}")
    sys.modules[module.__name__] = module  # dataclasses need the module to be registered
    module.KEY = VARIANTS[name][1]
    exec(compile(source, module.__name__, "exec"), module.__dict__)  # noqa: S102
    return module.allocate


def run(scenario: Scenario, variant: str = "A", hook=None):
    """@brief Simulate one day with a variant objective (CSP policy).
    @param scenario The scenario.
    @param variant Variant letter.
    @param hook Optional reposition hook (used to observe states).
    @return The SimulationResult.
    """
    original = simulator.allocate
    simulator.allocate = variant_allocate(variant)
    try:
        return simulator.simulate(scenario, reposition=hook)
    finally:
        simulator.allocate = original


def training_days(n: int = 5) -> list[Path]:
    """@brief The first n training folders listed in data/Scenarios/splits.csv.
    @param n Number of days.
    @return Their folders.
    """
    with (SCENARIOS / "splits.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "training"]
    return [SCENARIOS / r["scenario"] for r in rows[:n]]


def pct(a: int, b: int) -> str:
    """@brief "x.x%" or "n/a"."""
    return f"{100 * a / b:.1f}%" if b else "n/a"


def table(header: list[str], rows: list[list]) -> list[str]:
    """@brief A Markdown table."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)]


# ---------------------------------------------------------------- 1. D3 objective variants

def objective_variants(days: list[Path]) -> tuple[list[str], str]:
    """@brief Section 1: the four objective variants on the given days (pooled over the days).
    @param days Training day folders.
    @return (Markdown lines, letter of the variant with the highest deadlines-met %).
    """
    rows, per_day_rows, best = [], [], ("", -1.0)
    for v, (label, _) in VARIANTS.items():
        tot = on = handled = 0
        resp_sum = 0.0
        k_on, k_tot = Counter(), Counter()
        crit_on = crit_tot = 0
        sizes = Counter()
        mr_single = mr_pair = mr_unhandled = 0
        mr_single_by = Counter()
        per_day = []
        for folder in days:
            s = load_scenario(folder)
            res = run(s, v)
            st = compute_statistics(s.incidents, res.assignments, res.unhandled)
            per_day.append(f"{st.deadlines_met_pct:.1f}")
            team: dict[str, list] = defaultdict(list)
            for a in res.assignments:
                team[a.incident_id].append(a)
            for inc in s.incidents:
                k = len(inc.required_skills)
                members = team.get(inc.id)
                ok = bool(members) and members[0].team_arrival <= inc.deadline
                tot += 1
                k_tot[k] += 1
                on += ok
                k_on[k] += ok
                if inc.priority == "Critical":
                    crit_tot += 1
                    crit_on += ok
                if members:
                    handled += 1
                    resp_sum += members[0].team_arrival - inc.timestamp
                    sizes[len(members)] += 1
                if inc.required_skills == MED_RESCUE:
                    if not members:
                        mr_unhandled += 1
                    elif len(members) == 1:
                        mr_single += 1
                        mr_single_by[members[0].responder_id] += 1
                    else:
                        mr_pair += 1
        dm = 100 * on / tot
        if dm > best[1]:
            best = (v, dm)
        by = ", ".join(f"{r} {n}" for r, n in sorted(mr_single_by.items()))
        rows.append([v, label, f"{dm:.1f}%", pct(k_on[1], k_tot[1]), pct(k_on[2], k_tot[2]),
                     pct(crit_on, crit_tot), f"{resp_sum / handled:.1f}",
                     ", ".join(f"{n} x {k}" for k, n in sorted(sizes.items())),
                     f"{mr_single} ({by}) / {mr_pair} / {mr_unhandled}"])
        per_day_rows.append([v, *per_day])
    lines = [f"## 1. Objective variants (CSP), pooled over {len(days)} training days",
             "", "Days: " + ", ".join(d.name for d in days), ""]
    lines += table(["Var", "Objective", "Deadlines met", "1-skill on time", "2-skill on time",
                    "Critical on time", "Avg response (s)", "Team sizes (count x size)",
                    "Medical emergency;Rescue: alone (by whom) / pair / unhandled"], rows)
    lines += ["", "Deadlines met per day (%):", ""]
    lines += table(["Var", *(d.name for d in days)], per_day_rows)
    lines += ["", f"Highest deadlines met: variant {best[0]} ({best[1]:.1f}%)"]
    return lines, best[0]


# ---------------------------------------------------------------- 2. attribution

def attribution() -> list[str]:
    """@brief Section 2: full rules vs shifts ignored vs two-skill incidents removed vs both."""
    rows = []
    for label, no_shifts, single_only in [("(i) full A2 rules", False, False),
                                          ("(ii) shifts ignored", True, False),
                                          ("(iii) two-skill incidents removed", False, True),
                                          ("(iv) both", True, True)]:
        s = load_scenario(QUICKSTART)
        if no_shifts:
            s.shifts = {r.id: ALWAYS_ON_DUTY for r in s.responders}
        if single_only:
            s.incidents = [i for i in s.incidents if len(i.required_skills) == 1]
        res = run(s, "A")
        st = compute_statistics(s.incidents, res.assignments, res.unhandled)
        arrival = {a.incident_id: a.team_arrival for a in res.assignments}
        single = [i for i in s.incidents if len(i.required_skills) == 1]
        s_on = sum(1 for i in single if i.id in arrival and arrival[i.id] <= i.deadline)
        s_resp = [arrival[i.id] - i.timestamp for i in single if i.id in arrival]
        rows.append([label, len(s.incidents), pct(s_on, len(single)),
                     f"{sum(s_resp) / len(s_resp):.1f}", f"{st.avg_response_time:.1f}",
                     f"{st.deadlines_met_pct:.1f}%", len(res.unhandled)])
    return ["## 2. Attribution on data/Quickstart/Scenario1 (variant A)", ""] + table(
        ["Run", "Incidents", "Single-skill on time", "Single-skill avg response (s)",
         "All handled avg response (s)", "Deadlines met (all)", "Unhandled at end"], rows)


# ---------------------------------------------------------------- 3. idle capacity

def idle_capacity(days: list[Path], variants: list[str]) -> list[str]:
    """@brief Section 3: responders on duty with nothing committed (free_at <= t), every 300 s."""
    lines = [f"## 3. Idle capacity: on duty and free_at <= t, sampled every 300 s (t = 300..43200), "
             f"{len(days)} training days", ""]
    for v in variants:
        samples: dict[str, list[int]] = defaultdict(list)  # vehicle type -> counts
        blocks: dict[tuple[str, int], list[int]] = defaultdict(list)
        for folder in days:
            s = load_scenario(folder)
            vtype = {r.id: r.type for r in s.responders}
            types_ = sorted(set(vtype.values()))

            def hook(t, states, routes, s=s, vtype=vtype, types_=types_):
                count = Counter(vtype[rid] for rid, st in states.items()
                                if on_duty(s.shifts, rid, t) and st.free_at <= t)
                for ty in types_:
                    samples[ty].append(count[ty])
                    blocks[(ty, min(int(t // 7200), 5))].append(count[ty])
                return states, []  # observe only: states unchanged, no moves

            run(s, v, hook)
        types_all = sorted(samples)
        header = ["Vehicle type", "Mean over day",
                  *(f"{2 * b:02d}-{2 * b + 2:02d} h" for b in range(6))]
        rows = [[ty, f"{sum(samples[ty]) / len(samples[ty]):.2f}",
                 *(f"{sum(blocks[(ty, b)]) / len(blocks[(ty, b)]):.2f}" for b in range(6))]
                for ty in types_all]
        lines += [f"Variant {v}: {VARIANTS[v][0]}", ""] + table(header, rows) + [""]
    return lines


def main() -> None:
    """@brief Run all three diagnostics, write results/diagnostics/*.md and print them."""
    OUT.mkdir(parents=True, exist_ok=True)
    days = training_days(5)
    sec1, best = objective_variants(days)
    sec2 = attribution()
    sec3 = idle_capacity(days, sorted({"A", best}))
    for name, lines in [("d3_objective", sec1), ("attribution", sec2), ("idle_capacity", sec3)]:
        text = "\n".join(lines) + "\n"
        (OUT / f"{name}.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()

"""@brief Phase 7 (A2): frozen evaluation on held-out days (no-leakage rule 3).

python -m src.evaluate [--data data/Evaluation] [--tag ""]
  -> results/eval_per_day<tag>.csv, results/eval<tag>.md, and (default data only)
     results/forecast_eval.md with a validation-day and an evaluation-day section.

data/Evaluation (seed 73) was never used for training or for choosing settings. The model file
models/forecaster.json is only read. Every policy runs on the same days with the same tick, tau,
reposition interval and max_move; every plan is checked by the independent validator (0 errors).
Comparisons are PAIRED per day: the same incidents, shifts and city for every policy.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from src.data_loader import load_city, load_incidents, load_scenario
from src.districts import N_DISTRICTS, demand_map, waiting_nodes
from src.features import SAMPLE_TIMES, target
from src.forecasters import NAMES, make_forecaster
from src.incident_source import GENERATOR_DIR
from src.reposition import INTERVAL, MAX_MOVE, Repositioner
from src.simulator import simulate
from src.statistics import (compute_day_statistics, compute_statistics, format_statistics)
from src.validator import check_statistics, validate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
POLICIES = [("csp", "none"), ("greedy", "none"), ("csp", "tod"), ("csp", "persistence"),
            ("csp", "linear"), ("csp", "mlp")]
TICK, TAU = 1.0, 0.5
# (statistic, higher is better?) used for the paired comparisons
PAIRED = [("deadlines_met_pct", True), ("critical_on_time_pct", True), ("weighted_missed", False)]
COMPARISONS = [*((f"{p}+{r}", "csp+none") for p, r in POLICIES[1:]),
               ("csp+mlp", "csp+tod"), ("csp+mlp", "csp+persistence")]


def eval_days(data: Path) -> list[str]:
    """@brief Folder names of the evaluation split (splits.csv order).
    @param data The evaluation data folder.
    @return Names.
    """
    with (data / "splits.csv").open() as f:
        return [r["scenario"] for r in csv.DictReader(f) if r["split"] == "evaluation"]


def run_day(folder: Path, policy: str, reposition: str, waiting: list[str]) -> dict:
    """@brief Simulate and validate one day with one policy; return its statistics.
    @param folder The day's scenario folder.
    @param policy "csp" or "greedy".
    @param reposition "none" or a forecaster name.
    @param waiting Waiting node per district.
    @return Row of statistics.
    @exception RuntimeError If the validator finds an error.
    """
    s = load_scenario(folder)
    hook = None
    if reposition != "none":
        dm = demand_map(s)
        hook = Repositioner(s, make_forecaster(reposition, dm), dm, waiting, MAX_MOVE)
    res = simulate(s, tau=TAU, policy=policy, tick=TICK, reposition_interval=INTERVAL, reposition=hook)
    st = compute_statistics(s.incidents, res.assignments, res.unhandled)
    day = compute_day_statistics(s.incidents, res.assignments, res.unhandled, s.shifts, res.rounds,
                                 res.moves)
    from run import plan_entries  # the plan exactly as run.py writes it
    plan = json.loads(json.dumps(plan_entries(res)))
    moves = json.loads(json.dumps(res.moves))
    errors, _ = validate(plan, s, tau=TAU, moves=moves)
    errors += check_statistics(plan, s, format_statistics(st, day=day), tau=TAU, moves=moves)
    if errors:
        raise RuntimeError(f"{folder.name} {policy}+{reposition}: {len(errors)} validator errors, "
                           f"first: {errors[0]}")
    crit = st.per_priority.get("Critical")
    return {
        "day": folder.name, "policy": f"{policy}+{reposition}", "incidents": st.total,
        "handled": st.handled, "deadlines_met_pct": round(st.deadlines_met_pct, 4),
        "critical_on_time_pct": round(100 * crit.on_time / crit.total, 4) if crit else 100.0,
        "weighted_missed": st.weighted_missed,
        "avg_response_s": round(st.avg_response_time or 0.0, 4),
        "one_skill_on_time_pct": round(100 * day.by_skills.get(1, (0, 1))[0] / max(day.by_skills.get(1, (0, 1))[1], 1), 4),
        "two_skill_on_time_pct": round(100 * day.by_skills.get(2, (0, 1))[0] / max(day.by_skills.get(2, (0, 1))[1], 1), 4),
        "unhandled": day.unhandled_end, "overtime_s": round(day.overtime, 4), "moves": day.moves,
        "move_time_s": round(day.move_time, 4), "moves_cut": res.cut_moves,
        "team_size_2": day.team_sizes.get(2, 0), "validator_errors": 0,
    }


def summary_tables(rows: list[dict]) -> list[str]:
    """@brief eval.md: mean ± sd per policy, then paired differences.
    @param rows All per-day rows.
    @return Markdown lines.
    """
    names = [f"{p}+{r}" for p, r in POLICIES]
    cols = [("deadlines_met_pct", "Deadlines met %"), ("critical_on_time_pct", "Critical on time %"),
            ("weighted_missed", "Weighted missed"), ("avg_response_s", "Avg response (s)"),
            ("unhandled", "Unhandled"), ("overtime_s", "Overtime (s)"), ("moves", "Moves"),
            ("move_time_s", "Move time (s)"), ("moves_cut", "Moves cut by a dispatch")]
    by = {n: [r for r in rows if r["policy"] == n] for n in names}
    lines = ["## Per policy: mean ± standard deviation over days", "",
             "| Policy | " + " | ".join(c for _, c in cols) + " |", "|---|" + "---|" * len(cols)]
    for n in names:
        cells = []
        for key, _ in cols:
            vals = [r[key] for r in by[n]]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):.1f} ± {sd:.1f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired comparisons (same days): mean difference A - B and days better / equal / worse for A",
              "", "| A | B | " + " | ".join(f"{k} (mean diff; b/e/w)" for k, _ in PAIRED) + " |",
              "|---|---|" + "---|" * len(PAIRED)]
    for a, b in COMPARISONS:
        cells = []
        for key, higher in PAIRED:
            diffs = [ra[key] - rb[key] for ra, rb in zip(by[a], by[b])]
            better = sum(1 for d in diffs if (d > 1e-9 if higher else d < -1e-9))
            worse = sum(1 for d in diffs if (d < -1e-9 if higher else d > 1e-9))
            cells.append(f"{statistics.mean(diffs):+.2f}; {better}/{len(diffs) - better - worse}/{worse}")
        lines.append(f"| {a} | {b} | " + " | ".join(cells) + " |")
    return lines


def forecast_section(title: str, days: list[list]) -> list[str]:
    """@brief Forecast MSE and hottest-district hit rate per vehicle type for the four forecasters.
    @param title Section title.
    @param days Incident lists of whole days.
    @return Markdown lines.
    """
    dm = demand_map(load_city(GENERATOR_DIR / "city"))
    n_types = len(dm.vehicle_types)
    rows = []
    for fname in NAMES:
        f = make_forecaster(fname, dm)
        se, count, hits, total = 0.0, 0, [0] * n_types, [0] * n_types
        for day in days:
            for t in SAMPLE_TIMES:
                released = [i for i in day if i.timestamp <= t]
                pred, true = f.predict(released, t), target(dm, day, t)
                se += sum((p - y) ** 2 for p, y in zip(pred, true))
                count += len(true)
                for v in range(n_types):
                    actual = [true[d * n_types + v] for d in range(N_DISTRICTS)]
                    if max(actual) == 0:
                        continue
                    guess = [pred[d * n_types + v] for d in range(N_DISTRICTS)]
                    total[v] += 1
                    hits[v] += actual[guess.index(max(guess))] == max(actual)
        rates = [h / n if n else 0.0 for h, n in zip(hits, total)]
        rows.append([fname, f"{se / count:.4f}", *(f"{100 * r:.1f}%" for r in rates),
                     f"{100 * sum(rates) / n_types:.1f}%"])
    header = ["Forecaster", "MSE", *(f"Hit rate {vt}" for vt in dm.vehicle_types), "Hit rate mean"]
    return [f"## {title} ({len(days)} days, {len(SAMPLE_TIMES)} samples per day)", "",
            "| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows)]


def write_forecast_eval(eval_data: Path) -> str:
    """@brief results/forecast_eval.md with a validation-day and an evaluation-day section.
    @param eval_data The evaluation data folder.
    @return The text written.
    """
    from src.train_forecaster import DATA, split_days
    load = lambda folder, names: [sorted(load_incidents(folder / n / "incidents.csv"),  # noqa: E731
                                         key=lambda i: i.timestamp) for n in names]
    lines = ["# Forecast quality", "",
             "Written by src/evaluate.py (tools/forecast_eval.py writes the same file). MSE: mean over "
             "samples and the 18 outputs of (forecast - target)^2. Hit rate per vehicle type: over the "
             "samples where that type has demand in the next hour, the fraction in which the forecast's "
             "top district (ties: lowest number) is one of the districts with the highest actual demand. "
             "The validation days were also used to choose H, the learning rate and the early-stopping "
             "epoch; the evaluation days (seed 73) were not used for anything before this.", ""]
    lines += forecast_section("Validation days (seed 42)", load(DATA, split_days()["validation"]))
    lines += ["", *forecast_section("Evaluation days (seed 73)", load(eval_data, eval_days(eval_data)))]
    text = "\n".join(lines) + "\n"
    (RESULTS / "forecast_eval.md").write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    """@brief Run every policy on every evaluation day, write the CSV and the tables."""
    ap = argparse.ArgumentParser(description="frozen evaluation on held-out days")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "Evaluation")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _scale07")
    args = ap.parse_args(argv)
    args.data = args.data.resolve()
    start = time.perf_counter()
    waiting = waiting_nodes(load_city(GENERATOR_DIR / "city"), TAU)
    days = eval_days(args.data)
    rows = []
    for name in days:
        for policy, reposition in POLICIES:
            rows.append(run_day(args.data / name, policy, reposition, waiting))
        print(f"  {name} done ({time.perf_counter() - start:.0f} s)", file=sys.stderr)
    with (RESULTS / f"eval_per_day{args.tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Frozen evaluation on {len(days)} held-out days ({args.data.relative_to(ROOT)})", "",
             f"Written by src/evaluate.py. Settings for every policy: tick {TICK:g} s, tau {TAU}, "
             f"reposition interval {INTERVAL:g} s, max move {MAX_MOVE:g} s, models/forecaster.json "
             f"(read only). Every plan: 0 validator errors (statistics included). Per-day values: "
             f"results/eval_per_day{args.tag}.csv.", "", *summary_tables(rows)]
    text = "\n".join(lines) + "\n"
    (RESULTS / f"eval{args.tag}.md").write_text(text)
    print(text)
    if args.tag == "":
        print(write_forecast_eval(args.data))
    print(f"total runtime {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()

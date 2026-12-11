"""@brief Entry point of the system.

Usage:
  python run.py SCENARIO_FOLDER [options]                          (replay its incidents.csv)
  python run.py --generate --seed 42 --split training --day 0 [options]   (city from generator/city)
Options: --out DIR, --policy csp|greedy, --tick 1, --reposition none|tod|persistence|linear|mlp,
         --reposition-interval 300, --max-move 900, --tau 0.5, --unobserved-traffic 1.0,
         --node-limit 100000.

Writes DIR/plan.json (list of {responder_id, incident_id, path, time}; one entry per team member),
DIR/moves.json and DIR/statistics.txt, then validates the written plan with the independent
validator. Default DIR = output/<folder name> or output/generated-<split>-<seed>-<day>.
Times are in seconds. Exit code 0 = valid plan, 1 = validator errors, 2 = invalid options.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.allocation import NODE_LIMIT, id_key
from src.data_loader import load_city, load_scenario
from src.districts import demand_map, waiting_nodes
from src.forecasters import NAMES as FORECASTERS
from src.forecasters import make_forecaster
from src.incident_source import GENERATOR_DIR, GeneratorSource
from src.reposition import Repositioner
from src.search import heuristic_description, heuristic_is_admissible
from src.simulator import POLICIES, SimulationResult, simulate
from src.statistics import compute_day_statistics, compute_statistics, format_statistics
from src.validator import check_statistics, validate


def plan_entries(result: SimulationResult) -> list[dict]:
    """@brief The plan.json entries: EXACTLY the four keys from the assignment.

    time = when the responder starts the assignment; entries are sorted by time, then responder id.
    @param result The simulation result.
    @return List of dicts ready for json.dumps.
    """
    ordered = sorted(result.assignments, key=lambda a: (a.start, id_key(a.responder_id)))
    return [
        {"responder_id": a.responder_id, "incident_id": a.incident_id,
         "path": list(a.path), "time": a.start}
        for a in ordered
    ]


def _tau(text: str) -> float:
    """@brief argparse type for --tau: must lie in (0, 1].

    tau = 0 would close every road; tau above 1 is meaningless.
    @param text The command-line value.
    @return The value as float.
    @exception argparse.ArgumentTypeError If out of range.
    """
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"tau must be in (0, 1], got {value}")
    return value


def _multiplier(text: str) -> float:
    """@brief argparse type for --unobserved-traffic: must be ≥ 1.

    A multiplier below 1 would make a road faster than its free-flow time, which breaks the premise
    of the A* heuristic (cost ≥ distance / max_speed).
    @param text The command-line value.
    @return The value as float.
    @exception argparse.ArgumentTypeError If below 1.
    """
    value = float(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"--unobserved-traffic must be >= 1, got {value}")
    return value


def _positive_int(text: str) -> int:
    """@brief argparse type for --node-limit: must be ≥ 1.
    @param text The command-line value.
    @return The value as int.
    @exception argparse.ArgumentTypeError If below 1.
    """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"--node-limit must be >= 1, got {value}")
    return value


def _positive_float(text: str) -> float:
    """@brief argparse type for --tick and --reposition-interval: must be > 0.
    @param text The command-line value.
    @return The value as float.
    @exception argparse.ArgumentTypeError If not positive.
    """
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"value must be > 0, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    """@brief Run one scenario: load, simulate, write the outputs, validate.
    @param argv Command-line arguments (default: sys.argv).
    @return Exit code: 0 if the written plan is valid, 1 if the validator finds errors.
    """
    parser = argparse.ArgumentParser(description="Emergency response decision-support system")
    parser.add_argument("scenario", type=Path, nargs="?",
                        help="scenario folder, e.g. Scenarios/small (omit with --generate)")
    parser.add_argument("--generate", action="store_true",
                        help="release incidents from the generator instead of a folder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["training", "validation", "evaluation"],
                        default="training")
    parser.add_argument("--day", type=int, default=0, help="zero-based day index in the split")
    parser.add_argument("--demand-scale", type=_positive_float, default=1.0)
    parser.add_argument("--tick", type=_positive_float, default=1.0,
                        help="seconds between release/allocation steps")
    parser.add_argument("--reposition", choices=["none", *FORECASTERS], default="none",
                        help="where idle responders wait: none = where the last job ended, else "
                             "spread over the districts by that forecaster (same rule for all)")
    parser.add_argument("--reposition-interval", type=_positive_float, default=300.0)
    parser.add_argument("--max-move", type=_positive_float, default=900.0,
                        help="repositioning trips longer than this (s) are not made")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default output/<name>)")
    parser.add_argument("--tau", type=_tau, default=0.5,
                        help="road unusable if P(Blocked) >= tau, in (0, 1]")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="csp")
    parser.add_argument("--unobserved-traffic", type=_multiplier, default=1.0,
                        help="traffic multiplier for roads without observations, >= 1")
    parser.add_argument("--node-limit", type=_positive_int, default=NODE_LIMIT,
                        help="CSP search nodes per round before the best plan so far is used")
    args = parser.parse_args(argv)
    if args.generate == (args.scenario is not None):
        parser.error("give either a scenario folder or --generate, not both")

    if args.generate:
        scenario = load_city(GENERATOR_DIR / "city")
        source = GeneratorSource(args.seed, args.split, args.day, args.demand_scale)
        name = f"generated-{args.split}-{args.seed}-{args.day}"
        a2 = True
    else:
        scenario = load_scenario(args.scenario)
        source = None  # replay the folder's incidents.csv
        name = args.scenario.name
        a2 = (args.scenario / "shifts.csv").exists()  # A1 folders keep the A1 statistics text
    if args.reposition != "none" and not a2:
        parser.error("--reposition needs an Assignment 2 city (a folder with shifts.csv, or --generate)")
    out = args.out or Path("output") / name
    out.mkdir(parents=True, exist_ok=True)

    # The A* heuristic needs every road to be at least as long as the straight line: check the data.
    notes = [f"Route search: {heuristic_description(scenario)}"]
    if not heuristic_is_admissible(scenario):
        print(f"WARNING: {heuristic_description(scenario)}; using uniform-cost search")

    hook = None
    if args.reposition != "none":  # the frozen forecaster file is only READ
        dm = demand_map(scenario)
        hook = Repositioner(scenario, make_forecaster(args.reposition, dm), dm,
                            waiting_nodes(scenario, args.tau), args.max_move)
    result = simulate(scenario, tau=args.tau, unobserved_traffic=args.unobserved_traffic,
                      policy=args.policy, node_limit=args.node_limit, source=source,
                      tick=args.tick, reposition_interval=args.reposition_interval, reposition=hook)
    scenario.incidents = result.released  # the day's incidents (for --generate: as released)
    if result.limit_rounds:
        rounds = ", ".join(f"t = {t:g}" for t in result.limit_rounds)
        warning = (f"CSP node limit ({args.node_limit}) hit in round(s) {rounds}: "
                   f"best plan found so far used, may not be optimal")
        print(f"WARNING: {warning}")
        notes.append(f"WARNING: {warning}")
    stats = compute_statistics(scenario.incidents, result.assignments, result.unhandled)
    day = compute_day_statistics(scenario.incidents, result.assignments, result.unhandled,
                                 scenario.shifts, result.rounds, result.moves) if a2 else None
    header = f"policy {args.policy}, tau {args.tau}, unobserved traffic {args.unobserved_traffic}"
    if args.reposition != "none":
        header += f", reposition {args.reposition}"

    (out / "plan.json").write_text(json.dumps(plan_entries(result), indent=2) + "\n")
    (out / "moves.json").write_text(json.dumps(result.moves, indent=2) + "\n")
    (out / "statistics.txt").write_text(format_statistics(stats, header, notes, day))

    avg = "n/a" if stats.avg_response_time is None else f"{stats.avg_response_time:.1f} s"
    print(f"{name} ({header}): {stats.handled}/{stats.total} handled, "
          f"{stats.responders_used} responders, avg response {avg}, "
          f"deadlines met {stats.deadlines_met_pct:.1f}% -> {out}")

    # Validate what was WRITTEN, read back from disk, with the independent validator.
    plan = json.loads((out / "plan.json").read_text())
    moves = json.loads((out / "moves.json").read_text())
    errors, warnings = validate(plan, scenario, tau=args.tau,
                                unobserved_traffic=args.unobserved_traffic, moves=moves)
    if not errors:  # the statistics check assumes a schema-valid plan
        errors += check_statistics(plan, scenario, (out / "statistics.txt").read_text(),
                                   tau=args.tau, unobserved_traffic=args.unobserved_traffic,
                                   moves=moves)
    for issue in errors:
        print(f"  ERROR {issue.code}: {issue.message}")
    print(f"plan valid: {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

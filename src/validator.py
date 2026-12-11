"""@brief Phase 7 (A1) + Phase 4 (A2): independent plan validator.

INDEPENDENT of the planner: it reads plan.json, moves.json and the raw scenario files and uses only
data_loader and cost_model (the model's DEFINITION of travel time and P(Blocked)). It never imports
search, allocation, simulator or duty; a test checks that. The duty rules are re-implemented below
as plain scans. Travel times are recomputed by summing the edge costs along each path, so a wrong
route, a wrong cost or a wrong team timing in the planner shows up here.

Team timing (D1): a member arrives at start + path time; the TEAM arrives when its last member
arrives; the work starts then, and every member is busy until finish = team arrival + time_required.

Errors (the plan breaks a hard constraint):
  - schema: entry is not {responder_id: str, incident_id: str, path: non-empty list, time: number ≥ 0}
    (moves: {responder_id, path, time, arrival})
  - unknown_id: responder or incident id not in the scenario
  - duplicate: the same responder appears twice for one incident (the extra entry is skipped)
  - capability: the team's capabilities together do not cover the incident's required skills
  - path_start: first node is not where the responder is at that moment: its base (start_location)
    for its first activity or when the activity starts in a later shift than the previous activity
    ended (D5), otherwise the previous incident or move destination
  - path_end: last node is not the incident location
  - no_road: consecutive nodes without a DIRECTED road between them
  - blocked_road: road with P(Blocked) ≥ tau
  - repeated_node: the path visits a node twice
  - before_timestamp: job starts before the incident is known (clairvoyance)
  - before_available: job starts before the responder's time_until_available
  - off_duty: a job or move starts outside every shift of its responder (D4)
  - next_shift: a member's finish is not before its next shift start (D5)
  - overlap: per responder (jobs and moves in time order) an activity starts before the previous
    one ends (tolerance 1e-6)
  - move_arrival: a move's arrival differs from start + path time

Warnings: late (recomputed team arrival > deadline) and unhandled (incident missing from the plan).

@note LIMITATION: validity is relative to the BELIEVED road states (P(Blocked) < tau) and to EXPECTED
travel times under the model. A valid plan can still use a road that is in reality blocked; the
validator shares the cost model, so a wrong model is not detected here (the unit tests do that).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.cost_model import EdgeCost, edge_costs
from src.data_loader import Incident, Scenario, Shifts

TOLERANCE = 1e-6
KEYS = {"responder_id", "incident_id", "path", "time"}
MOVE_KEYS = {"responder_id", "path", "time", "arrival"}


@dataclass(frozen=True)
class Issue:
    """@brief One validation error or warning.

    @par Fields
    - code: machine-readable code (e.g. "overlap"), used by the fault-injection tests.
    - message: human-readable explanation.
    """
    code: str
    message: str


@dataclass(frozen=True)
class _Job:
    """@brief A schema-valid, non-duplicate plan entry with its recomputed own arrival.

    @par Fields
    - index: position in plan.json.
    - responder_id, incident, path, time: the entry.
    - arrival: time + recomputed travel time, None if the path uses a non-existent road.
    """
    index: int
    responder_id: str
    incident: Incident
    path: list[str]
    time: float
    arrival: float | None


@dataclass(frozen=True)
class _Activity:
    """@brief A job or a move on a responder's timeline.

    @par Fields
    - time: start; end: when it is free again (None if unknown); where: description for messages.
    - path: the route; destination: where the responder is afterwards.
    """
    time: float
    end: float | None
    where: str
    path: list[str]
    destination: str


# ------------------------------------------------ duty rules, re-implemented (no import of src.duty)

def _shift_at(shifts: Shifts, rid: str, t: float) -> tuple[float, float] | None:
    """@brief The shift [start, end) of rid that contains t, by a plain scan.
    @param shifts Responder id -> shifts.
    @param rid Responder id.
    @param t Time (s).
    @return The shift, or None if off duty.
    """
    return next(((s, e) for s, e in shifts[rid] if s <= t < e), None)


def _next_shift_start(shifts: Shifts, rid: str, t: float) -> float | None:
    """@brief The first shift start of rid strictly after t, by a plain scan.
    @param shifts Responder id -> shifts.
    @param rid Responder id.
    @param t Time (s).
    @return That start, or None.
    """
    return min((s for s, _ in shifts[rid] if s > t), default=None)


def _schema_ok(entry: Any, keys: set[str] = KEYS) -> bool:
    """@brief Whether a plan (or move) entry has exactly the expected keys with the right types.
    @param entry One element of plan.json (or moves.json).
    @param keys The expected keys.
    @return True if valid (bool is rejected as a number).
    """
    if not isinstance(entry, dict) or set(entry) != keys:
        return False
    numbers = [entry[k] for k in ("time", "arrival") if k in keys]
    return (
        isinstance(entry["responder_id"], str)
        and ("incident_id" not in keys or isinstance(entry["incident_id"], str))
        and isinstance(entry["path"], list) and len(entry["path"]) > 0
        and all(isinstance(n, str) for n in entry["path"])
        and all(isinstance(x, (int, float)) and not isinstance(x, bool)  # bool is a subclass of int
                and math.isfinite(x) and x >= 0 for x in numbers)
    )


def travel_time(path: list[str], costs: dict[tuple[str, str], EdgeCost]) -> float | None:
    """@brief Expected travel time = Σ edge costs along the path.

    Uses base · status_mult · traffic_mult also for blocked roads, so the arrival can still be
    computed; the blocked road itself is reported as a separate error.
    @param path Node ids of the route.
    @param costs Edge costs.
    @return The travel time in seconds, or None if a road does not exist.
    """
    total = 0.0
    for a, b in zip(path, path[1:]):
        c = costs.get((a, b))
        if c is None:
            return None
        total += c.base * c.status_mult * c.traffic_mult
    return total


def _road_issues(where: str, path: list[str], costs: dict, tau: float) -> list[Issue]:
    """@brief no_road / blocked_road / repeated_node errors of one path.
    @param where Prefix for the messages.
    @param path The path.
    @param costs Edge costs.
    @param tau Blocked threshold.
    @return The errors.
    """
    issues = []
    if len(set(path)) != len(path):
        issues.append(Issue("repeated_node", f"{where}: path visits a node twice: {path}"))
    for a, b in zip(path, path[1:]):
        if (a, b) not in costs:
            issues.append(Issue("no_road", f"{where}: no road {a}->{b}"))
        elif not costs[(a, b)].usable:
            issues.append(Issue("blocked_road", f"{where}: road {a}->{b} has "
                                f"P(Blocked) = {costs[(a, b)].p_blocked:.3f} >= tau {tau}"))
    return issues


def team_timing(jobs: list[_Job]) -> dict[str, tuple[float | None, float | None]]:
    """@brief Incident id -> (team arrival, finish), recomputed from the members' paths (D1).
    @param jobs The valid jobs.
    @return (None, None) for a team with an unknown member arrival.
    """
    teams: dict[str, list[_Job]] = {}
    for j in jobs:
        teams.setdefault(j.incident.id, []).append(j)
    timing = {}
    for iid, members in teams.items():
        if any(m.arrival is None for m in members):
            timing[iid] = (None, None)
        else:
            arrival = max(m.arrival for m in members)  # all skills on scene
            timing[iid] = (arrival, arrival + members[0].incident.time_required)
    return timing


def validate(
    plan: Any, scenario: Scenario, tau: float = 0.5, unobserved_traffic: float = 1.0,
    moves: Any = None,
) -> tuple[list[Issue], list[Issue]]:
    """@brief Validate a plan (and its moves) against the hard constraints.
    @param plan The parsed plan.json.
    @param scenario The scenario (raw data).
    @param tau Blocked threshold used for the plan.
    @param unobserved_traffic Multiplier used for the plan.
    @param moves The parsed moves.json (None or [] = no moves).
    @return (errors, warnings) as lists of Issue.
    """
    errors: list[Issue] = []
    warnings: list[Issue] = []
    if not isinstance(plan, list):
        return [Issue("schema", "plan is not a list")], warnings
    moves = moves or []
    if not isinstance(moves, list):
        return [Issue("schema", "moves is not a list")], warnings

    costs = edge_costs(scenario, tau=tau, unobserved_traffic=unobserved_traffic)
    responders = {r.id: r for r in scenario.responders}
    incidents = {i.id: i for i in scenario.incidents}
    shifts = scenario.shifts
    seen: set[tuple[str, str]] = set()
    jobs: list[_Job] = []

    # Pass 1: per entry (schema, ids, duplicates, path shape, start time, duty)
    for k, entry in enumerate(plan):
        where = f"entry {k}"
        if not _schema_ok(entry):
            errors.append(Issue("schema", f"{where}: wrong keys or types: {entry!r}"))
            continue
        rid, iid, path, time = entry["responder_id"], entry["incident_id"], entry["path"], entry["time"]
        where = f"entry {k} ({rid} -> {iid})"
        if rid not in responders or iid not in incidents:
            errors.append(Issue("unknown_id", f"{where}: unknown responder or incident id"))
            continue
        if (iid, rid) in seen:
            errors.append(Issue("duplicate", f"{where}: {rid} appears twice for {iid}"))
            continue
        seen.add((iid, rid))
        resp, inc = responders[rid], incidents[iid]
        if path[-1] != inc.location:
            errors.append(Issue("path_end", f"{where}: path ends at {path[-1]}, incident is at {inc.location}"))
        errors += _road_issues(where, path, costs, tau)
        if time < inc.timestamp:
            errors.append(Issue("before_timestamp", f"{where}: starts at {time} before the "
                                f"incident is known at {inc.timestamp}"))
        if time < resp.time_until_available:
            errors.append(Issue("before_available", f"{where}: starts at {time}, {rid} is "
                                f"busy until {resp.time_until_available}"))
        if _shift_at(shifts, rid, time) is None:
            errors.append(Issue("off_duty", f"{where}: starts at {time}, outside every shift of {rid}"))
        travel = travel_time(path, costs)
        jobs.append(_Job(k, rid, inc, path, time, None if travel is None else time + travel))

    # Pass 2: per incident (team): skills covered (D1, D2) and every member done before its next shift (D5)
    timing = team_timing(jobs)
    for iid, (arrival, finish) in timing.items():
        members = [j for j in jobs if j.incident.id == iid]
        inc = members[0].incident
        covered = frozenset().union(*(responders[m.responder_id].capabilities for m in members))
        if not inc.required_skills <= covered:
            missing = ", ".join(sorted(inc.required_skills - covered))
            errors.append(Issue("capability", f"{iid}: team {[m.responder_id for m in members]} "
                                f"does not cover {missing}"))
        if finish is None:
            continue
        for m in members:
            nxt = _next_shift_start(shifts, m.responder_id, m.time)
            if nxt is not None and finish >= nxt:
                errors.append(Issue("next_shift", f"entry {m.index} ({m.responder_id} -> {iid}): team "
                                    f"finishes at {finish:.2f}, next shift starts at {nxt}"))

    # Moves (repositioning): schema, roads, arrival = start + path time, on duty at the start
    activities: dict[str, list[_Activity]] = {rid: [] for rid in responders}
    for k, mv in enumerate(moves):
        where = f"move {k}"
        if not _schema_ok(mv, MOVE_KEYS):
            errors.append(Issue("schema", f"{where}: wrong keys or types: {mv!r}"))
            continue
        rid, path, time = mv["responder_id"], mv["path"], mv["time"]
        if rid not in responders:
            errors.append(Issue("unknown_id", f"{where}: unknown responder {rid}"))
            continue
        where = f"move {k} ({rid})"
        errors += _road_issues(where, path, costs, tau)
        travel = travel_time(path, costs)
        if travel is not None and abs(time + travel - mv["arrival"]) > TOLERANCE:
            errors.append(Issue("move_arrival", f"{where}: arrival {mv['arrival']}, start + path "
                                f"time = {time + travel:.2f}"))
        if _shift_at(shifts, rid, time) is None:
            errors.append(Issue("off_duty", f"{where}: starts at {time}, outside every shift of {rid}"))
        activities[rid].append(_Activity(time, mv["arrival"], where, path, path[-1]))
    for j in jobs:
        activities[j.responder_id].append(_Activity(
            j.time, timing[j.incident.id][1], f"entry {j.index} ({j.responder_id} -> {j.incident.id})",
            j.path, j.incident.location))

    # Pass 3: per responder timeline (jobs and moves in time order): path start and overlap
    for rid, acts in activities.items():
        location, free_at = responders[rid].start_location, None  # None: no previous activity
        for act in sorted(acts, key=lambda a: a.time):
            shift = _shift_at(shifts, rid, act.time)
            if free_at is not None and shift is not None and shift[0] > free_at:
                location = responders[rid].start_location  # D5: a new shift starts at the base
            if act.path[0] != location:
                errors.append(Issue("path_start", f"{act.where}: path starts at {act.path[0]}, "
                                    f"{rid} is at {location}"))
            if free_at is not None and act.time < free_at - TOLERANCE:
                errors.append(Issue("overlap", f"{act.where}: starts at {act.time:.2f}, previous "
                                    f"activity ends at {free_at:.2f}"))
            location, free_at = act.destination, act.end  # after a job: at the incident (A1 dec. 8)

    # Warnings: late teams and unhandled incidents
    for iid, (arrival, _) in timing.items():
        inc = incidents[iid]
        if arrival is not None and arrival > inc.deadline:
            warnings.append(Issue("late", f"{iid}: arrives {arrival:.2f}, deadline {inc.deadline} "
                                  f"(+{arrival - inc.deadline:.2f} s)"))
    for iid in incidents:
        if iid not in timing:
            warnings.append(Issue("unhandled", f"{iid} is not in the plan"))
    return errors, warnings


def plan_statistics(
    plan: list[dict], scenario: Scenario, tau: float = 0.5, unobserved_traffic: float = 1.0
) -> dict[str, float | None]:
    """@brief The four required statistics recomputed from plan.json alone (TEAM arrivals).
    @param plan A schema-valid plan.
    @param scenario The scenario.
    @param tau Blocked threshold.
    @param unobserved_traffic Multiplier for roads without observations.
    @return Dict with handled, responders_used, avg_response_time, deadlines_met_pct.
    """
    arrivals = _plan_team_arrivals(plan, scenario, tau, unobserved_traffic)
    incidents = {i.id: i for i in scenario.incidents}
    response = [arrivals[i] - incidents[i].timestamp for i in arrivals]
    on_time = sum(1 for i in arrivals if arrivals[i] <= incidents[i].deadline)
    return {
        "handled": len(arrivals),
        "responders_used": len({e["responder_id"] for e in plan}),
        "avg_response_time": sum(response) / len(response) if response else None,
        "deadlines_met_pct": 100.0 * on_time / len(incidents) if incidents else 100.0,
    }


def _plan_team_arrivals(plan: list[dict], scenario: Scenario, tau: float,
                        unobserved_traffic: float) -> dict[str, float]:
    """@brief Incident id -> team arrival (latest member arrival) from plan.json alone.
    @param plan A schema-valid plan.
    @param scenario The scenario.
    @param tau Blocked threshold.
    @param unobserved_traffic Multiplier for roads without observations.
    @return Team arrivals of the incidents whose member paths all exist.
    """
    costs = edge_costs(scenario, tau=tau, unobserved_traffic=unobserved_traffic)
    incidents = {i.id: i for i in scenario.incidents}
    members: dict[str, list[float | None]] = {}
    for e in plan:
        if e["incident_id"] in incidents:
            travel = travel_time(e["path"], costs)
            members.setdefault(e["incident_id"], []).append(None if travel is None else e["time"] + travel)
    return {i: max(a) for i, a in members.items() if None not in a}


def day_statistics(plan: list[dict], scenario: Scenario, moves: list[dict], tau: float = 0.5,
                   unobserved_traffic: float = 1.0) -> dict[str, Any]:
    """@brief The checkable Assignment 2 statistics recomputed from plan.json and moves.json alone.
    @param plan A schema-valid plan.
    @param scenario The scenario.
    @param moves A schema-valid moves list.
    @param tau Blocked threshold.
    @param unobserved_traffic Multiplier for roads without observations.
    @return Dict: by_skills {k: (on time, total)}, unhandled_end, overtime, team_sizes, moves, move_time.
    """
    arrivals = _plan_team_arrivals(plan, scenario, tau, unobserved_traffic)
    by_id = {i.id: i for i in scenario.incidents}
    by_skills = {}
    for k in sorted({len(i.required_skills) for i in scenario.incidents}):
        group = [i for i in scenario.incidents if len(i.required_skills) == k]
        by_skills[k] = (sum(1 for i in group if i.id in arrivals and arrivals[i.id] <= i.deadline),
                        len(group))
    overtime = 0.0
    for e in plan:
        shift = _shift_at(scenario.shifts, e["responder_id"], e["time"])
        if shift is not None and e["incident_id"] in arrivals:
            finish = arrivals[e["incident_id"]] + by_id[e["incident_id"]].time_required
            overtime += max(0.0, finish - shift[1])
    sizes = Counter(Counter(e["incident_id"] for e in plan).values())
    return {"by_skills": by_skills,
            "unhandled_end": sum(1 for i in scenario.incidents if i.id not in {e["incident_id"] for e in plan}),
            "overtime": overtime, "team_sizes": dict(sorted(sizes.items())),
            "moves": len(moves), "move_time": sum(m["arrival"] - m["time"] for m in moves)}


_STAT_PATTERNS = {
    "handled": r"\*\s*(\d+) incidents handled",
    "responders_used": r"\*\s*(\d+) responders used",
    "avg_response_time": r"Average response time\s*:\s*([\d.]+|n/a)",
    "deadlines_met_pct": r"Deadlines met\s*:\s*([\d.]+)%",
}


def check_statistics(
    plan: list[dict], scenario: Scenario, statistics_text: str,
    tau: float = 0.5, unobserved_traffic: float = 1.0, moves: list[dict] | None = None,
) -> list[Issue]:
    """@brief Compare statistics.txt with values recomputed from plan.json (and moves.json).

    The four A1 lines are always checked; the "Assignment 2 details" block is checked when present
    (deadlines per skill count, unhandled at end of day, overtime, team sizes, moves).
    @param plan A schema-valid plan.
    @param scenario The scenario.
    @param statistics_text Contents of statistics.txt.
    @param tau Blocked threshold.
    @param unobserved_traffic Multiplier for roads without observations.
    @param moves The moves (None = no moves).
    @return List of "statistics" Issues (empty if everything matches within the printed precision).
    """
    expected = plan_statistics(plan, scenario, tau, unobserved_traffic)
    errors: list[Issue] = []
    for key, pattern in _STAT_PATTERNS.items():
        m = re.search(pattern, statistics_text)
        if m is None:
            errors.append(Issue("statistics", f"{key}: line not found in statistics.txt"))
            continue
        value, want = m.group(1), expected[key]
        if value == "n/a" or want is None:
            ok = value == "n/a" and want is None
        elif key in ("handled", "responders_used"):
            ok = int(value) == want
        else:  # printed with one decimal
            ok = abs(float(value) - want) <= 0.05 + 1e-9
        if not ok:
            errors.append(Issue("statistics", f"{key}: statistics.txt says {value}, plan gives {want}"))
    if "Assignment 2 details:" not in statistics_text:
        return errors
    day = day_statistics(plan, scenario, moves or [], tau, unobserved_traffic)
    expected_lines = [f" * Deadlines met, {k}-skill incidents: {on} / {total} "
                      for k, (on, total) in day["by_skills"].items()]
    expected_lines += [f" * Unhandled at end of day: {day['unhandled_end']}\n",
                       " * Team sizes: " + (", ".join(f"{n} x size {s}" for s, n in
                                                     day["team_sizes"].items()) or "none") + "\n",
                       f" * Moves: {day['moves']} (total move time "]
    for line in expected_lines:
        if line not in statistics_text:
            errors.append(Issue("statistics", f"expected line not in statistics.txt: {line.strip()!r}"))
    for key, pattern in (("overtime", r"Overtime \(work after shift end\): ([\d.]+) s"),
                         ("move_time", r"total move time ([\d.]+) s")):  # printed with one decimal
        m = re.search(pattern, statistics_text)
        if m is None or abs(float(m.group(1)) - day[key]) > 0.05 + 1e-6:
            errors.append(Issue("statistics", f"{key}: statistics.txt says "
                                f"{m.group(1) if m else 'nothing'}, plan gives {day[key]:.2f}"))
    return errors

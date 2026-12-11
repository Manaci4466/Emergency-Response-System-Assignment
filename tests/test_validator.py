"""Phase 7 tests: the independent validator accepts the real plans and catches injected faults."""
import ast
import copy
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from run import plan_entries
from src.cost_model import edge_costs
from src.data_loader import load_scenario
from src.simulator import simulate
from src.statistics import compute_statistics, format_statistics
from src.validator import check_statistics, validate

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "Scenarios"
SMALL = load_scenario(SCENARIOS / "small")


def real_plan(scenario, policy: str = "csp") -> list[dict]:
    """The plan exactly as run.py writes it (JSON round trip)."""
    return json.loads(json.dumps(plan_entries(simulate(scenario, policy=policy))))


def test_validator_is_independent_of_the_planner() -> None:
    tree = ast.parse((ROOT / "src" / "validator.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not imported & {"src.search", "src.allocation", "src.simulator", "src.duty"}, imported


@pytest.mark.parametrize("name", ["small", "medium", "large"])
@pytest.mark.parametrize("policy", ["csp", "greedy"])
def test_real_plans_are_valid(name: str, policy: str) -> None:
    s = load_scenario(SCENARIOS / name)
    result = simulate(s, policy=policy)
    plan = json.loads(json.dumps(plan_entries(result)))
    errors, warnings = validate(plan, s)
    assert errors == []
    # the warnings agree with the planner: late = its late assignments, unhandled = its unhandled
    late = {w.message.split(":")[0] for w in warnings if w.code == "late"}
    assert late == {a.incident_id for a in result.assignments if a.late}
    assert {w.message.split()[0] for w in warnings if w.code == "unhandled"} == set(result.unhandled)
    # the four statistics in statistics.txt match a recomputation from plan.json alone
    text = format_statistics(compute_statistics(s.incidents, result.assignments, result.unhandled))
    assert check_statistics(plan, s, text) == []


def test_statistics_mismatch_is_caught() -> None:
    plan = real_plan(SMALL)
    result = simulate(SMALL)
    text = format_statistics(compute_statistics(SMALL.incidents, result.assignments, result.unhandled))
    wrong = text.replace("Deadlines met: 28.6%", "Deadlines met: 100.0%")
    assert [e.code for e in check_statistics(plan, SMALL, wrong)] == ["statistics"]


# ------------------------------------------------------------------ fault injection
# Each fault changes the real small CSP plan (or builds a one-entry plan) so that EXACTLY ONE
# hard constraint is broken. The chosen entries are the last job of their responder where needed,
# so that the fault cannot cascade into the next job (e.g. a wrong path start).
#
# small CSP plan:  R1 I2 [N1,H1,N2] 0      R2 I4 [H1,N2] 0        R3 I3 [N2,H1,N4,N3] 0
#                  R4 I1 [N3,N4] 10        R4 I6 [N4,H1,N1] 91.1  R1 I5 [N2,N1] 122.2
#                  R3 I7 [N3,N4,H1] 151.2

COSTS = edge_costs(SMALL)


def entry(plan: list[dict], incident_id: str) -> dict:
    return next(e for e in plan if e["incident_id"] == incident_id)


def drop_middle_node(plan):
    # I3: N2,H1,N4,N3 -> N2,N4,N3 is blocked (0.527), so look for a drop that gives NO road at all
    for e in plan:
        p = e["path"]
        for k in range(1, len(p) - 1):
            if (p[k - 1], p[k + 1]) not in COSTS:
                e["path"] = p[:k] + p[k + 1:]
                return plan
    raise AssertionError("no path where dropping a middle node removes the road")


def through_blocked_road(plan):
    entry(plan, "I2")["path"] = ["N1", "N2"]  # N1->N2: P(Blocked) = 0.527 >= 0.5
    return plan


def wrong_first_node(plan):
    e = entry(plan, "I6")  # R4's last job, really starts at N4 (where I1 was)
    e["path"] = ["N2", "N1"]  # a usable road to the right destination, but R4 is not at N2
    return plan


def wrong_last_node(plan):
    entry(plan, "I7")["path"] = ["N3", "N4"]  # stops one node early (I7 is at H1)
    return plan


def incapable_responder(_plan):
    return [{"responder_id": "R1", "incident_id": "I4", "path": ["N1", "H1", "N2"], "time": 0}]
    # R1 (fire suppression, rescue) cannot do First aid; the rest of the entry is fine


def before_timestamp(_plan):
    return [{"responder_id": "R1", "incident_id": "I5", "path": ["N1"], "time": 0}]
    # R1 is at N1, can do Rescue, but I5 only becomes known at t = 50


def r4_before_available(plan):
    entry(plan, "I1")["time"] = 5.0  # R4 is busy until 10
    return plan


def same_incident_twice(plan):
    return plan + [copy.deepcopy(entry(plan, "I7"))]


def overlapping_jobs(plan):
    entry(plan, "I6")["time"] = 85.0  # R4 arrives at I1 at 81.1 and needs 10 s there
    return plan


def unknown_id(plan):
    return plan + [{"responder_id": "R1", "incident_id": "I99", "path": ["N1"], "time": 500}]


def missing_key(plan):
    del entry(plan, "I7")["time"]
    return plan


def wrong_type(plan):
    entry(plan, "I7")["time"] = "151"
    return plan


def repeated_node(plan):
    entry(plan, "I7")["path"] = ["N3", "N4", "N3", "N4", "H1"]
    return plan


FAULTS: list[tuple[str, Callable, str]] = [
    ("drop a middle path node", drop_middle_node, "no_road"),
    ("route through small N1->N2 (blocked at tau 0.5)", through_blocked_road, "blocked_road"),
    ("wrong first node", wrong_first_node, "path_start"),
    ("wrong last node", wrong_last_node, "path_end"),
    ("incapable responder", incapable_responder, "capability"),
    ("time before the incident timestamp", before_timestamp, "before_timestamp"),
    ("R4 starts before 10", r4_before_available, "before_available"),
    ("same incident twice", same_incident_twice, "duplicate"),
    ("two overlapping jobs of one responder", overlapping_jobs, "overlap"),
    ("unknown id", unknown_id, "unknown_id"),
    ("missing key", missing_key, "schema"),
    ("wrong type (time as string)", wrong_type, "schema"),
    ("repeated node in path", repeated_node, "repeated_node"),
]


@pytest.mark.parametrize("name, fault, expected", FAULTS, ids=[f[0] for f in FAULTS])
def test_fault_injection(name: str, fault: Callable, expected: str) -> None:
    plan = fault(real_plan(SMALL))
    errors, _ = validate(plan, SMALL)
    assert [e.code for e in errors] == [expected], [str(e) for e in errors]


def test_fault_table() -> None:
    """Prints the fault -> caught table for the report."""
    rows = []
    for name, fault, expected in FAULTS:
        errors, _ = validate(fault(real_plan(SMALL)), SMALL)
        codes = [e.code for e in errors]
        rows.append((name, expected, "yes" if codes == [expected] else f"NO {codes}"))
    width = max(len(r[0]) for r in rows)
    print("\n" + f"{'Injected fault':<{width}}  {'Expected error':<17} Caught")
    for name, expected, caught in rows:
        print(f"{name:<{width}}  {expected:<17} {caught}")
    assert all(r[2] == "yes" for r in rows)


# ------------------------------------------------------------------ Assignment 2 (Phase 4)

import dataclasses

from src.data_loader import load_city
from src.incident_source import GENERATOR_DIR, GeneratorSource
from src.search import astar
from src.statistics import compute_day_statistics

A2 = load_city(GENERATOR_DIR / "city")
A2_RESULT = simulate(A2, source=GeneratorSource(42, "training", 0))  # seed 42, training day 0
A2.incidents = A2_RESULT.released
A2_COSTS = edge_costs(A2)
BY_ID = {i.id: i for i in A2.incidents}
FINISH = {(a.responder_id, a.incident_id): a.finish for a in A2_RESULT.assignments}


def a2_plan() -> list[dict]:
    return json.loads(json.dumps(plan_entries(A2_RESULT)))


def timeline(plan, rid):
    """The responder's entries in time order."""
    return sorted((e for e in plan if e["responder_id"] == rid), key=lambda e: e["time"])


def team_size(plan, iid):
    return sum(1 for e in plan if e["incident_id"] == iid)


def shift_at(rid, t):
    return next(((s, e) for s, e in A2.shifts[rid] if s <= t < e), None)


def last_single_jobs(plan):
    """(entry, previous entry or None) for one-member jobs that are their responder's LAST activity."""
    for rid in sorted(A2.shifts):
        tl = timeline(plan, rid)
        if tl and team_size(plan, tl[-1]["incident_id"]) == 1:
            yield tl[-1], (tl[-2] if len(tl) > 1 else None)


def end_of(e):
    return FINISH[(e["responder_id"], e["incident_id"])]


def f_skill_not_covered(plan):
    for iid in sorted({e["incident_id"] for e in plan if team_size(plan, e["incident_id"]) == 2}):
        for e in (x for x in plan if x["incident_id"] == iid):
            if timeline(plan, e["responder_id"])[-1] is e:  # dropped member does nothing afterwards
                plan.remove(e)
                return plan
    raise AssertionError("no suitable two-member team")


def f_off_duty(plan):
    e, _ = next(last_single_jobs(plan))
    e["time"] = shift_at(e["responder_id"], e["time"])[1]  # shift_end itself is off duty
    return plan


def f_before_timestamp(plan):
    for e, prev in last_single_jobs(plan):
        ts = BY_ID[e["incident_id"]].timestamp
        shift = shift_at(e["responder_id"], e["time"])
        if e["time"] == ts and shift[0] <= ts - 1 and (prev is None or end_of(prev) <= ts - 1):
            e["time"] = ts - 1
            return plan
    raise AssertionError("no suitable job")


def f_overlap(plan):
    for e, prev in last_single_jobs(plan):
        if prev is not None and shift_at(e["responder_id"], end_of(prev) - 1) == \
                shift_at(e["responder_id"], e["time"]) and end_of(prev) - 1 >= BY_ID[e["incident_id"]].timestamp:
            e["time"] = end_of(prev) - 1  # starts 1 s before the previous job is done
            return plan
    raise AssertionError("no suitable job")


def single_jobs(plan):
    """(previous, entry, next) for every one-member job (previous / next may be None)."""
    for rid in sorted(A2.shifts):
        tl = timeline(plan, rid)
        for k, e in enumerate(tl):
            if team_size(plan, e["incident_id"]) == 1:
                yield (tl[k - 1] if k else None), e, (tl[k + 1] if k + 1 < len(tl) else None)


def f_path_start_after_shift_change(plan):
    for prev, e, nxt_job in single_jobs(plan):
        rid = e["responder_id"]
        if prev is None or shift_at(rid, e["time"])[0] <= end_of(prev):
            continue  # not the first job of a new shift
        loc = BY_ID[prev["incident_id"]].location
        route = astar(A2, A2_COSTS, loc, BY_ID[e["incident_id"]].location)
        if loc == e["path"][0] or route is None:
            continue
        finish = e["time"] + route[1] + BY_ID[e["incident_id"]].time_required
        nxt_shift = next((s for s, _ in A2.shifts[rid] if s > e["time"]), None)
        if (nxt_shift is None or finish < nxt_shift) and (nxt_job is None or finish <= nxt_job["time"]):
            e["path"] = route[0]  # starts where the last job ended instead of at the base
            return plan
    raise AssertionError("no job after a shift change")


def move_then_unchanged_job(plan):
    """A legal 1-road move between two jobs of one shift; the next job still starts at the incident."""
    for rid in sorted(A2.shifts):
        tl = timeline(plan, rid)
        for j1, j2 in zip(tl, tl[1:]):
            loc = BY_ID[j1["incident_id"]].location
            if shift_at(rid, end_of(j1)) != shift_at(rid, j2["time"]) or j2["path"][0] != loc:
                continue
            for road in A2.out_edges[loc]:
                c = A2_COSTS[(road.source, road.target)]
                if c.usable and end_of(j1) + c.cost <= j2["time"]:
                    return [{"responder_id": rid, "path": [loc, road.target], "time": end_of(j1),
                             "arrival": end_of(j1) + c.cost}]
    raise AssertionError("no gap for a move")


def f_broken_path(plan):
    for e, _ in last_single_jobs(plan):
        p = e["path"]
        for k in range(1, len(p) - 1):
            if (p[k - 1], p[k + 1]) not in A2_COSTS:
                e["path"] = p[:k] + p[k + 1:]
                return plan
    raise AssertionError("no path to break")


A2_FAULTS = [
    ("skill not covered (a team member dropped)", f_skill_not_covered, "capability"),
    ("off-duty start", f_off_duty, "off_duty"),
    ("start before timestamp", f_before_timestamp, "before_timestamp"),
    ("overlap with the previous job", f_overlap, "overlap"),
    ("wrong path start after a shift change", f_path_start_after_shift_change, "path_start"),
    ("broken path", f_broken_path, "no_road"),
]


def test_a2_real_plan_is_valid() -> None:
    plan = a2_plan()
    errors, warnings = validate(plan, A2, moves=[])
    assert errors == []
    late = {w.message.split(":")[0] for w in warnings if w.code == "late"}
    assert late == {a.incident_id for a in A2_RESULT.assignments if a.late}


@pytest.mark.parametrize("name, fault, expected", A2_FAULTS, ids=[f[0] for f in A2_FAULTS])
def test_a2_fault_injection(name: str, fault: Callable, expected: str) -> None:
    errors, _ = validate(fault(a2_plan()), A2, moves=[])
    assert [e.code for e in errors] == [expected], [str(e) for e in errors]


def test_a2_wrong_path_start_after_a_move() -> None:
    plan = a2_plan()
    move = move_then_unchanged_job(plan)
    assert validate(plan, A2, moves=[])[0] == []  # without the move the plan is valid
    errors, _ = validate(plan, A2, moves=move)  # the next job should now start at the move's end
    assert [e.code for e in errors] == ["path_start"], [str(e) for e in errors]
    assert move[0]["responder_id"] in errors[0].message


def test_a2_member_working_into_next_shift_is_caught() -> None:
    """A responder whose later jobs are removed (they become unhandled warnings) gets one job with a
    huge time_required, so its team finishes after its next shift starts."""
    plan = a2_plan()
    for prev, e, nxt_job in single_jobs(plan):
        rid = e["responder_id"]
        later = [x for x in timeline(plan, rid) if x["time"] > e["time"]]
        if any(s > e["time"] for s, _ in A2.shifts[rid]) and \
                all(team_size(plan, x["incident_id"]) == 1 for x in later):
            break
    else:
        raise AssertionError("no suitable responder")
    plan = [x for x in plan if x not in later]
    inc = BY_ID[e["incident_id"]]
    s = load_city(GENERATOR_DIR / "city")
    s.incidents = [dataclasses.replace(inc, time_required=40000.0) if i.id == inc.id else i
                   for i in A2.incidents]
    errors, _ = validate(plan, s, moves=[])
    assert [x.code for x in errors] == ["next_shift"], [str(x) for x in errors]


def test_a2_statistics_mismatch_is_caught() -> None:
    plan = a2_plan()
    st = compute_statistics(A2.incidents, A2_RESULT.assignments, A2_RESULT.unhandled)
    day = compute_day_statistics(A2.incidents, A2_RESULT.assignments, A2_RESULT.unhandled,
                                 A2.shifts, A2_RESULT.rounds)
    text = format_statistics(st, day=day)
    assert check_statistics(plan, A2, text, moves=[]) == []
    size2 = day.team_sizes[2]
    wrong = text.replace(f"{size2} x size 2", f"{size2 + 1} x size 2")
    assert [e.code for e in check_statistics(plan, A2, wrong, moves=[])] == ["statistics"]


def test_team_members_share_arrival_and_finish_before_next_shift() -> None:
    """D1 + D5 on a real day: one team arrival per incident = the last member's own arrival, and
    every member is done (team arrival + time_required) before its next shift starts."""
    teams: dict[str, list] = {}
    for a in A2_RESULT.assignments:
        teams.setdefault(a.incident_id, []).append(a)
    for iid, members in teams.items():
        arrival = max(m.arrival for m in members)
        assert {m.team_arrival for m in members} == {arrival}, iid
        for m in members:
            assert m.finish == arrival + BY_ID[iid].time_required
            nxt = next((s for s, _ in A2.shifts[m.responder_id] if s > m.start), None)
            assert nxt is None or m.finish < nxt, (iid, m.responder_id)
    assert any(len(m) == 2 for m in teams.values())


def test_a2_fault_table() -> None:
    """Prints the A2 fault -> caught table for the report."""
    rows = []
    for name, fault, expected in A2_FAULTS:
        codes = [e.code for e in validate(fault(a2_plan()), A2, moves=[])[0]]
        rows.append((name, expected, "yes" if codes == [expected] else f"NO {codes}"))
    plan = a2_plan()
    codes = [e.code for e in validate(plan, A2, moves=move_then_unchanged_job(plan))[0]]
    rows.append(("wrong path start after a move", "path_start", "yes" if codes == ["path_start"] else f"NO {codes}"))
    width = max(len(r[0]) for r in rows)
    print("\n" + f"{'Injected fault (A2 day)':<{width}}  {'Expected error':<17} Caught")
    for name, expected, caught in rows:
        print(f"{name:<{width}}  {expected:<17} {caught}")
    assert all(r[2] == "yes" for r in rows)


def test_a2_overlapping_move_is_caught() -> None:
    """A (zero-length) move that starts 1 s before the responder's job is done."""
    plan = a2_plan()
    for prev, e, nxt_job in single_jobs(plan):
        rid, f = e["responder_id"], end_of(e)
        if shift_at(rid, f - 1) == shift_at(rid, e["time"]) and (nxt_job is None or nxt_job["time"] >= f):
            loc = BY_ID[e["incident_id"]].location
            move = [{"responder_id": rid, "path": [loc], "time": f - 1, "arrival": f - 1}]
            errors, _ = validate(plan, A2, moves=move)
            assert [x.code for x in errors] == ["overlap"], [str(x) for x in errors]
            return
    raise AssertionError("no suitable job")

"""Phase 5 tests: CSP allocation for one round (t = 0)."""
import math
from itertools import permutations, product
from pathlib import Path

import pytest

from src.allocation import WEIGHTS, allocate, greedy, initial_states
from src.cost_model import edge_costs
from src.data_loader import Incident, load_scenario
from src.search import astar

SCENARIOS = Path(__file__).resolve().parent.parent / "Scenarios"


def round_zero(name: str):
    s = load_scenario(SCENARIOS / name)
    costs = edge_costs(s)
    incidents = [i for i in s.incidents if i.timestamp == 0]
    return s, costs, incidents, initial_states(s)


def test_small_t0_csp() -> None:
    s, costs, incidents, states = round_zero("small")
    assignments, unhandled, new_states, stats = allocate(s, costs, 0.0, incidents, states)
    got = {a.incident_id: a for a in assignments}
    assert unhandled == []
    assert {i: a.responder_id for i, a in got.items()} == {"I1": "R4", "I2": "R1", "I3": "R3", "I4": "R2"}
    assert got["I4"].arrival == pytest.approx(56.41, abs=0.01) and not got["I4"].late  # deadline 60
    assert got["I1"].start == 10.0  # R4 is busy until 10
    assert got["I1"].arrival == pytest.approx(81.09, abs=0.01) and got["I1"].late  # deadline 80
    assert got["I2"].path == ("N1", "H1", "N2")  # detour: N1->N2 is blocked at tau 0.5
    assert got["I2"].arrival == pytest.approx(92.24, abs=0.01) and got["I2"].late  # deadline 90
    assert got["I3"].arrival == pytest.approx(131.23, abs=0.01) and not got["I3"].late  # deadline 150
    assert stats.late_weight == 12  # I1 High 4 + I2 Critical 8
    assert not stats.hit_limit
    # after its job a responder waits at the incident location until it finishes
    assert new_states["R2"].location == "N2"
    assert new_states["R2"].free_at == pytest.approx(56.41 + 10, abs=0.01)
    print(f"\nsmall t=0: CSP nodes {stats.nodes}, late weight {stats.late_weight}, "
          f"response time {stats.response_time:.2f}")


def test_small_t0_greedy_is_worse() -> None:
    s, costs, incidents, states = round_zero("small")
    g_assign, _, _, g_stats = greedy(s, costs, 0.0, incidents, states)
    got = {a.incident_id: a for a in g_assign}
    assert got["I1"].responder_id == "R2"  # id order: I1 is handled first and grabs R2
    # I4 then goes to R2 QUEUED behind I1 (89.62 beats R4's 147.40), but it is still late
    assert got["I4"].responder_id == "R2"
    assert got["I4"].start == pytest.approx(23.31, abs=0.01)  # R2 finishes I1 at 13.31 + 10
    assert got["I4"].arrival == pytest.approx(89.62, abs=0.01) and got["I4"].late
    assert g_stats.late_weight == 16  # I2 8 + I4 8
    _, _, _, csp_stats = allocate(s, costs, 0.0, incidents, states)
    assert csp_stats.late_weight < g_stats.late_weight


def test_medium_t0_queueing_and_split() -> None:
    s, costs, incidents, states = round_zero("medium")
    assignments, unhandled, _, _ = allocate(s, costs, 0.0, incidents, states)
    got = {a.incident_id: a for a in assignments}
    assert got["I3"].responder_id == "R10" and got["I3"].arrival == 0.0  # R10 is already at N2
    assert got["I2"].responder_id == "R10"  # queued behind I3
    assert got["I2"].start == pytest.approx(10.0)  # I3 takes 10 s
    assert got["I2"].arrival == pytest.approx(20.78, abs=0.01) and got["I2"].late  # deadline 20
    # The map is split at tau 0.5: police unit R9 (N1) cannot reach the N2 side.
    assert astar(s, costs, "N1", "N2") is None and astar(s, costs, "N1", "N7") is None
    assert all(a.responder_id != "R9" for a in assignments)
    assert unhandled == []


def test_unknown_capability_is_unhandled() -> None:
    s, costs, incidents, states = round_zero("small")
    teleport = Incident("I99", "N1", "Critical", 100.0, "Teleportation", 0.0, 10.0)
    assignments, unhandled, _, _ = allocate(s, costs, 0.0, incidents + [teleport], states)
    assert unhandled == ["I99"]
    assert {a.incident_id for a in assignments} == {"I1", "I2", "I3", "I4"}  # the rest still assigned


def brute_force(s, costs, now, incidents, states):
    """Independent reference: EVERY order of the incidents x EVERY capable responder choice.

    Assignments are applied in that order with the same queueing rules. Shares only astar with
    the CSP. Returns (best objective, number of complete plans evaluated).
    """
    capable = [[r.id for r in s.responders if i.required_capability in r.capabilities]
               for i in incidents]
    routes: dict = {}  # cache only: same astar results, just not recomputed per plan
    best, evaluated = (math.inf, math.inf), 0
    for order in permutations(range(len(incidents))):
        for choice in product(*(capable[k] for k in order)):
            sts, late_w, resp, ok = dict(states), 0, 0.0, True
            for k, rid in zip(order, choice):
                inc, st = incidents[k], sts[rid]
                key = (st.location, inc.location)
                if key not in routes:
                    routes[key] = astar(s, costs, *key)
                route = routes[key]
                if route is None:
                    ok = False
                    break
                arrival = max(now, st.free_at) + route[1]
                late_w += WEIGHTS[inc.priority] if arrival > inc.deadline else 0
                resp += arrival - inc.timestamp
                sts[rid] = type(st)(inc.location, arrival + inc.time_required)
            if ok:
                evaluated += 1
                best = min(best, (late_w, resp))
    return best, evaluated


@pytest.mark.parametrize("name", ["small", "medium", "large"])
def test_csp_matches_brute_force_on_t0(name: str) -> None:
    s, costs, incidents, states = round_zero(name)
    _, _, _, stats = allocate(s, costs, 0.0, incidents, states)
    (bf_late, bf_resp), evaluated = brute_force(s, costs, 0.0, incidents, states)
    print(f"\n{name} t=0: CSP nodes {stats.nodes} vs brute force {evaluated} complete plans "
          f"({len(incidents)} incidents)")
    assert stats.late_weight == bf_late
    assert stats.response_time == pytest.approx(bf_resp)
    # The CSP explores fewer nodes than brute force evaluates plans. NOTE: this is weak evidence
    # for pruning: even WITHOUT pruning the CSP needs only 11 / 7 / 202 nodes, because it tries
    # one incident order per branch while brute force tries all orders. See the next test.
    assert stats.nodes < evaluated


@pytest.mark.parametrize("name", ["small", "medium", "large"])
def test_pruning_saves_nodes_but_never_changes_the_answer(name: str) -> None:
    s, costs, incidents, states = round_zero(name)
    _, _, _, pruned = allocate(s, costs, 0.0, incidents, states)
    _, _, _, full = allocate(s, costs, 0.0, incidents, states, prune=False)
    print(f"\n{name} t=0: nodes with pruning {pruned.nodes}, without {full.nodes}")
    assert (pruned.late_weight, pruned.response_time) == pytest.approx(
        (full.late_weight, full.response_time))
    assert pruned.nodes <= full.nodes
    if name != "medium":  # pruning cuts branches on small (7 vs 11) and large (28 vs 202);
        assert pruned.nodes < full.nodes  # on medium the first plan is optimal and nothing is cut


def assignment_trap():
    """Hand-made trap where the FIRST solution found is not optimal (only main roads, 30 m/s).

        R1 at P1:  P1 -> X  30 m (1 s)    P1 -> Y  60 m (2 s)
        R2 at P2:  P2 -> X  60 m (2 s)    P2 -> Y 300 m (10 s)
    I1 at X and I2 at Y, both Medium with loose deadlines (everything on time), so only the
    response time matters. MRV tie -> I1 first; earliest arrival -> R1; then I2 must take R2:
    1 + 10 = 11 s. The optimum swaps them: 2 + 2 = 4 s. X and Y have no outgoing roads, so a
    responder cannot do both jobs.
    """
    from src.data_loader import Node, Responder, Road, Scenario
    small = load_scenario(SCENARIOS / "small")
    nodes = {n: Node(n, n, x, 0, "normal") for n, x in
             [("Y", -60), ("P1", 0), ("X", 30), ("P2", 90)]}
    roads = {(a, b): Road(a, b, d, "main", 30) for a, b, d in
             [("P1", "X", 30), ("P1", "Y", 60), ("P2", "X", 60), ("P2", "Y", 300)]}
    responders = [Responder("R1", "Unit", "P1", frozenset({"Help"}), True, 0.0),
                  Responder("R2", "Unit", "P2", frozenset({"Help"}), True, 0.0)]
    incidents = [Incident("I1", "X", "Medium", 1000.0, "Help", 0.0, 1.0),
                 Incident("I2", "Y", "Medium", 1000.0, "Help", 0.0, 1.0)]
    s = Scenario(nodes, roads, responders, incidents, {}, {}, small.road_model, small.traffic_model)
    return s, edge_costs(s), incidents, initial_states(s)


def test_branch_and_bound_improves_on_first_solution() -> None:
    s, costs, incidents, states = assignment_trap()
    mult = costs[("P1", "X")].status_mult  # same prior multiplier on every road (no reports)
    assignments, _, _, stats = allocate(s, costs, 0.0, incidents, states)
    assert {a.incident_id: a.responder_id for a in assignments} == {"I1": "R2", "I2": "R1"}
    assert stats.late_weight == 0
    assert stats.response_time == pytest.approx(4 * mult)
    assert stats.response_time == pytest.approx(brute_force(s, costs, 0.0, incidents, states)[0][1])
    # greedy falls into the trap
    _, _, _, g_stats = greedy(s, costs, 0.0, incidents, states)
    assert g_stats.response_time == pytest.approx(11 * mult)


# ---------------------------------------------------------------- Assignment 2 (Phase 2): teams + duty

import random
from itertools import combinations

from src.allocation import MoveInfo, RouteCache, ResponderState, minimal_covers
from src.data_loader import Scenario, load_city

CITY = Path(__file__).resolve().parent.parent / "generator" / "city"
A2 = load_city(CITY)
A2_COSTS = edge_costs(A2)
SKILLS = sorted(set().union(*(r.capabilities for r in A2.responders)))


def sub_city(responder_ids):
    """The A2 city with only some responders (and their shifts)."""
    rs = [r for r in A2.responders if r.id in responder_ids]
    return Scenario(A2.nodes, A2.roads, rs, [], A2.reports, A2.traffic_obs, A2.road_model,
                    A2.traffic_model, shifts={r.id: A2.shifts[r.id] for r in rs})


def responder(rid):
    return next(r for r in A2.responders if r.id == rid)


def test_route_cache_equals_fresh_astar() -> None:
    cache = RouteCache(A2, A2_COSTS)
    rng = random.Random(1)
    nodes = sorted(A2.nodes)
    for _ in range(200):
        a, b = rng.choice(nodes), rng.choice(nodes)
        fresh = astar(A2, A2_COSTS, a, b)
        for _ in range(2):  # second call is served from the cache
            got = cache.route(a, b)
            assert (got is None) == (fresh is None)
            if fresh is not None:
                assert got == (fresh[0], fresh[1])


# ---- independent brute force: every incident order x every team, rules re-implemented with scans

def bf_option(s, rid, st, inc, now):
    start = max(now, st.free_at)
    shift = next(((a, b) for a, b in s.shifts[rid] if a <= start < b), None)
    if shift is None:
        return None
    loc = responder(rid).start_location if shift[0] > st.free_at else st.location
    r = astar(s, A2_COSTS, loc, inc.location)
    return None if r is None else (rid, start, r[1] + start)


def bf_teams(s, inc, sts, now):
    K = inc.required_skills
    teams = []
    for size in range(1, len(K) + 1):
        for combo in combinations(s.responders, size):
            caps = [r.capabilities & K for r in combo]
            if set().union(*caps) != K:
                continue
            if any(set().union(*(c for j, c in enumerate(caps) if j != k)) == K for k in range(size)):
                continue  # a member adds no new skill
            opts = [bf_option(s, r.id, sts[r.id], inc, now) for r in combo]
            if any(o is None for o in opts):
                continue
            arrival = max(o[2] for o in opts)
            finish = arrival + inc.time_required
            if any(any(a > o[1] and finish >= a for a, _ in s.shifts[o[0]]) for o in opts):
                continue  # D5: a member's next shift starts before the team finishes
            teams.append(([o[0] for o in opts], arrival, finish))
    return teams


def brute_force_teams(s, now, incidents, states):
    """Best (late weight, team size, response time) over every order x every team per incident.

    Like allocate, incidents without any team at the START of the round are unhandled and left out
    of the objective; an incident that loses all its teams inside a branch is a forced miss.
    """
    incidents = [i for i in incidents if bf_teams(s, i, states, now)]
    best = (math.inf, 0, math.inf)

    def rec(order, sts, late_w, size, resp):
        nonlocal best
        if not order:
            best = min(best, (late_w, size, resp))
            return
        inc, rest = order[0], order[1:]
        teams = bf_teams(s, inc, sts, now)
        if not teams:  # forced miss, as in the CSP
            rec(rest, sts, late_w + WEIGHTS[inc.priority], size, resp)
        for members, arrival, finish in teams:
            new = {**sts, **{rid: ResponderState(inc.location, finish) for rid in members}}
            rec(rest, new, late_w + (WEIGHTS[inc.priority] if arrival > inc.deadline else 0),
                size + len(members), resp + arrival - inc.timestamp)

    for order in permutations(incidents):
        rec(list(order), dict(states), 0, 0, 0.0)
    return best


def random_round(seed):
    rng = random.Random(seed)
    s = sub_city(set(rng.sample([r.id for r in A2.responders], 6)))
    now = float(rng.randrange(0, 40000))
    nodes = sorted(A2.nodes)
    states = {r.id: ResponderState(rng.choice([r.start_location, rng.choice(nodes)]),
                                   max(0.0, now + rng.uniform(-600, 600))) for r in s.responders}
    pool = sorted(set().union(*(r.capabilities for r in s.responders)))
    incidents = []
    for k in range(rng.randint(1, 3)):
        skills = rng.sample(pool, rng.choice([1, 2, 2]))
        incidents.append(Incident(f"I{k + 1}", rng.choice(nodes), rng.choice(list(WEIGHTS)),
                                  now + rng.randint(240, 1200), ";".join(skills), now,
                                  float(rng.randint(360, 2400))))
    return s, now, incidents, states


def shares_a_responder(s, now, incidents, states):
    """True if one responder appears in teams of two different incidents of the round."""
    seen = [set().union(*(set(m) for m, _, _ in bf_teams(s, i, states, now))) for i in incidents]
    return any(a & b for a, b in combinations(seen, 2))


@pytest.mark.parametrize("seed", range(20))
def test_team_csp_matches_brute_force(seed: int) -> None:
    """CSP == brute force when no responder is shared; otherwise CSP >= brute force.

    Known A1 limitation (module docstring of allocation.py): MRV fixes the order in which a SHARED
    responder does its jobs, while the brute force tries every order. A scratch CSP that branched
    over every order matched the brute force on all 20 rounds, so this is the only difference.
    """
    s, now, incidents, states = random_round(seed)
    plan, _, _, st = allocate(s, A2_COSTS, now, incidents, states)
    assert_valid_plan(s, incidents, plan)
    _, _, _, full = allocate(s, A2_COSTS, now, incidents, states, prune=False)
    csp = (st.late_weight, st.team_size, st.response_time)
    bf = brute_force_teams(s, now, incidents, states)
    # pruning never changes the answer
    assert (full.late_weight, full.team_size) == csp[:2]
    assert full.response_time == pytest.approx(st.response_time)
    if shares_a_responder(s, now, incidents, states):
        # CSP >= brute force holds BY CONSTRUCTION: every plan the CSP can reach is also one of the
        # brute force's (order, team) combinations, so this only guards the two implementations.
        assert csp[:2] > bf[:2] or (csp[:2] == bf[:2] and csp[2] >= bf[2] - 1e-6)
    else:
        assert csp[:2] == bf[:2]
        assert csp[2] == pytest.approx(bf[2])


def assert_valid_plan(s, incidents, plan) -> None:
    """Every team covers its skills, starts on duty, ends before the next shift and is timed per D1."""
    by_id = {i.id: i for i in incidents}
    for iid in {a.incident_id for a in plan}:
        team = [a for a in plan if a.incident_id == iid]
        inc = by_id[iid]
        assert set().union(*(responder(a.responder_id).capabilities for a in team)) >= inc.required_skills
        arrival = max(a.arrival for a in team)
        for a in team:
            assert a.team_arrival == arrival and a.finish == arrival + inc.time_required
            assert a.late == (arrival > inc.deadline)
            assert any(x <= a.start < y for x, y in s.shifts[a.responder_id])  # D4
            assert all(not (x > a.start and a.finish >= x) for x, _ in s.shifts[a.responder_id])  # D5


# Measured on the 8 shared-responder rounds (seed: CSP - brute force, late weight / seconds):
# equal on 2, 3, 6; worse on 12 (0 / +2461 s), 16 (0 / +864 s), 10 (+4 / +3611 s),
# 14 (+4 / -1517 s: lateness ranks first) and 17 (+8 / +2878 s). Team sizes are always equal.
SHARED_GAPS = {2: (0, 0), 3: (0, 0), 6: (0, 0), 10: (4, 3611.4), 12: (0, 2461.0),
               14: (4, -1517.2), 16: (0, 864.0), 17: (8, 2878.2)}


def test_shared_responder_rounds_gap_report() -> None:
    """How much the MRV job-order limitation costs on the shared-responder rounds (printed with -s)."""
    shared = {}
    for seed in range(20):
        s, now, incidents, states = random_round(seed)
        if not shares_a_responder(s, now, incidents, states):
            continue
        st = allocate(s, A2_COSTS, now, incidents, states)[3]
        bf = brute_force_teams(s, now, incidents, states)
        assert st.team_size == bf[1]
        shared[seed] = (st.late_weight - bf[0], round(st.response_time - bf[2], 1))
    equal = [k for k, (dl, dr) in shared.items() if dl == 0 and abs(dr) < 0.1]
    print(f"\nshared-responder rounds: {len(shared)}; equal to brute force: {len(equal)}; "
          f"worse: {len(shared) - len(equal)} -> {shared}")
    assert shared.keys() == SHARED_GAPS.keys()
    for seed, gap in SHARED_GAPS.items():
        assert shared[seed] == pytest.approx(gap, abs=0.1), seed


def test_brute_force_rounds_are_not_trivial() -> None:
    """The equality branch above must cover real multi-incident, multi-skill rounds."""
    rounds = [random_round(seed) for seed in range(20)]
    exact = [r for r in rounds if not shares_a_responder(*r)]
    multi = [r for r in exact if len(r[2]) >= 2]
    teams2 = [r for r in exact if any(len(i.required_skills) == 2 for i in r[2])]
    print(f"\nbrute force: {len(exact)}/20 rounds without a shared responder, "
          f"{len(multi)} of them with >= 2 incidents, {len(teams2)} with a two-skill incident")
    assert len(multi) >= 3 and len(teams2) >= 5

def solve_one(rids, now, inc, states=None):
    s = sub_city(set(rids))
    sts = states or initial_states(s)
    return allocate(s, A2_COSTS, now, [inc], sts)


def test_two_skill_incident_gets_a_two_member_team() -> None:
    from src.duty import on_duty
    now = 1000.0
    on = [r for r in A2.responders if on_duty(A2.shifts, r.id, now)]
    # two skills that no single on-duty responder has, but two different ones do
    a, b = next((a, b) for a, b in combinations(SKILLS, 2)
                if not any({a, b} <= r.capabilities for r in on)
                and any(a in r.capabilities for r in on) and any(b in r.capabilities for r in on))
    inc = Incident("I1", "N50", "High", now + 900, f"{a};{b}", now, 600.0)
    assignments, unhandled, states, st = solve_one([r.id for r in A2.responders], now, inc)
    assert unhandled == [] and len(assignments) == 2 and st.team_size == 2
    team_arrival = max(x.arrival for x in assignments)
    assert all(x.team_arrival == team_arrival for x in assignments)  # all skills on scene
    assert all(x.finish == team_arrival + 600.0 for x in assignments)  # both busy until the end
    assert all(states[x.responder_id] == ResponderState("N50", x.finish) for x in assignments)
    assert {x.path[-1] for x in assignments} == {"N50"}  # own paths, both end at the incident


def test_off_duty_never_chosen_and_overrun_allowed() -> None:
    from src.duty import on_duty
    skill = sorted(responder("R4").capabilities)[0]
    inc = lambda now: Incident("I1", "N50", "Low", now + 2000, skill, now, 1000.0)
    # R4: [0, 3600), [10800, 25200), [32400, 43200); alone in the city
    a, unhandled, _, _ = solve_one(["R4"], 3599.0, inc(3599.0))
    assert unhandled == [] and a[0].start == 3599.0 and a[0].finish > 3600.0  # starts on duty, overruns
    a, unhandled, _, _ = solve_one(["R4"], 3600.0, inc(3600.0))
    assert a == [] and unhandled == ["I1"]  # shift_end itself is off duty
    # whole city, 40 random incidents at random times: every member starts on duty
    rng = random.Random(7)
    for k in range(40):
        now = float(rng.randrange(0, 43000))
        skills = ";".join(rng.sample(SKILLS, rng.choice([1, 2])))
        x = Incident("I1", rng.choice(sorted(A2.nodes)), "High", now + 900, skills, now, 900.0)
        for asg in solve_one([r.id for r in A2.responders], now, x)[0]:
            assert on_duty(A2.shifts, asg.responder_id, asg.start), (k, asg)


def test_shift_change_starts_from_base() -> None:
    skill = sorted(responder("R4").capabilities)[0]
    base = responder("R4").start_location
    away = ResponderState("N50", 2000.0)  # last job ended at N50 at t = 2000, in R4's first shift
    inc = lambda now: Incident("I1", "N80", "Low", now + 3000, skill, now, 100.0)
    same_shift = solve_one(["R4"], 2500.0, inc(2500.0), {"R4": away})[0][0]
    assert same_shift.path[0] == "N50"  # same shift: from where it is
    next_shift = solve_one(["R4"], 11000.0, inc(11000.0), {"R4": away})[0][0]
    assert next_shift.path[0] == base  # D5: a new shift starts at the base
    assert next_shift.start == 11000.0


def test_minimal_covers_have_no_redundant_member() -> None:
    cands = [("R1", frozenset({"A", "B"})), ("R2", frozenset({"A"})), ("R3", frozenset({"B"})),
             ("R4", frozenset({"A", "B", "C"})), ("R5", frozenset({"C"}))]
    assert minimal_covers(frozenset({"A", "B"}), cands) == [("R1",), ("R4",), ("R2", "R3")]
    assert minimal_covers(frozenset({"C"}), cands) == [("R4",), ("R5",)]
    # property on the real roster: every member of every cover adds a skill nobody else in it has
    roster = [(r.id, r.capabilities) for r in A2.responders]
    for a, b in combinations(SKILLS, 2):
        K = frozenset({a, b})
        for team in minimal_covers(K, roster):
            caps = {rid: c for rid, c in roster if rid in team}
            assert len(team) <= len(K)
            assert set().union(*caps.values()) >= K
            for rid in team:
                others = set().union(*(c for o, c in caps.items() if o != rid))
                assert not others >= K, (K, team, rid)


def test_member_never_works_into_its_next_shift() -> None:
    skill = sorted(responder("R4").capabilities)[0]
    long_job = lambda now: Incident("I1", "N50", "Low", now + 5000, skill, now, 20000.0)
    # at t = 0 R4's next shift starts at 10800 < finish: R4 may not take it
    assert solve_one(["R4"], 0.0, long_job(0.0))[1] == ["I1"]
    # in R4's last shift there is no next shift, so the same job is allowed (overtime)
    assert solve_one(["R4"], 33000.0, long_job(33000.0))[1] == []
    # property over the random rounds: finish < next shift start for every member
    from src.duty import next_shift_start
    for seed in range(20):
        s, now, incidents, states = random_round(seed)
        for a in allocate(s, A2_COSTS, now, incidents, states)[0]:
            nxt = next_shift_start(A2.shifts, a.responder_id, a.start)
            assert nxt is None or a.finish < nxt


def test_dispatch_during_a_move_starts_at_the_next_node() -> None:
    """D10: a unit moving along A->B->C leaves for the incident from the next node, when it gets there."""
    r4 = responder("R4")
    path, travel = RouteCache(A2, A2_COSTS).route(r4.start_location, "N50")
    assert len(path) >= 3
    cache = RouteCache(A2, A2_COSTS)
    times = [100.0]
    for a, b in zip(path, path[1:]):
        times.append(times[-1] + A2_COSTS[(a, b)].cost)
    moving = ResponderState(path[-1], times[-1], MoveInfo(tuple(path), tuple(times), 0))
    now = (times[0] + times[1]) / 2  # between the first and the second node
    skill = sorted(r4.capabilities)[0]
    inc = Incident("I1", "N80", "Low", now + 5000, skill, now, 100.0)
    (a,), _, _, _ = allocate(sub_city({"R4"}), A2_COSTS, now, [inc], {"R4": moving}, routes=cache)
    assert a.start == times[1] and a.path[0] == path[1]

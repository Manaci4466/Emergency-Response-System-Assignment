"""@brief Phase 6a (A1) + Phase 3 (A2): online simulation with incident releases and a pending pool.

Tick loop t = 0, tick, 2*tick, ..., horizon (D6). At each step:
  1. release_until(t): newly released incidents join the PENDING pool (no clairvoyance: the planner
     never sees an incident before its timestamp);
  2. if the pool is not empty AND something changed since the last attempt (a release, a responder
     became free, a shift started), run ONE allocation round over all pending incidents with the
     current responder states; assigned incidents leave the pool, the rest wait for the next change;
  3. every reposition_interval seconds, call the reposition hook (none until Phase 6).
Nothing else can make a pending incident assignable: start = max(now, free_at) only grows, routes
are static (D8), and an option only becomes valid when its start enters a shift.
Assignments are committed immediately (D7). Edge costs are computed ONCE from the t = 0 beliefs and
one RouteCache serves the whole day (D8). The A1 timestamps are whole seconds, so tick = 1 gives
exactly the A1 rounds; every A1 incident was handled, so the pending pool never changes them.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from src.allocation import (NODE_LIMIT, Assignment, ResponderState, RouteCache, allocate, greedy,
                            id_key, initial_states)
from src.cost_model import edge_costs
from src.data_loader import Incident, Scenario
from src.incident_source import CsvReplay, IncidentSource

POLICIES = {"csp": allocate, "greedy": greedy}
HORIZON = 43200.0  # one 12-hour day (s)

# Reposition hook: (t, states, routes) -> (new states, moves made). Phase 6 implements it.
RepositionHook = Callable[[float, dict[str, ResponderState], RouteCache],
                          tuple[dict[str, ResponderState], list]]


@dataclass(frozen=True)
class RoundStats:
    """@brief Statistics of one allocation round.

    @par Fields
    - time: the round's time (s).
    - incident_ids: the pending incidents of the round.
    - nodes, hit_limit, late_weight, response_time: copied from AllocationStats.
    - shared_responder: two incidents of the round had a responder in common in their teams.
    """
    time: float
    incident_ids: tuple[str, ...]
    nodes: int
    hit_limit: bool
    late_weight: float
    response_time: float
    shared_responder: bool = False


@dataclass(frozen=True)
class SimulationResult:
    """@brief Result of a complete simulation.

    @par Fields
    - policy, tau, unobserved_traffic: the settings used.
    - assignments: all assignments of all rounds (one per team member).
    - unhandled: ids of incidents still pending at the end of the day.
    - rounds: per-round statistics.
    - released: every incident released during the day, in release order.
    - moves: repositioning moves (empty until Phase 6).
    """
    policy: str
    tau: float
    unobserved_traffic: float
    assignments: list[Assignment]
    unhandled: list[str]
    rounds: list[RoundStats]
    released: list[Incident] = field(default_factory=list)
    moves: list = field(default_factory=list)

    @property
    def limit_rounds(self) -> list[float]:
        """@brief Times of the rounds in which the CSP hit its node limit.
        @return List of round times (empty in the provided scenarios).
        """
        return [r.time for r in self.rounds if r.hit_limit]


def simulate(
    scenario: Scenario, tau: float = 0.5, unobserved_traffic: float = 1.0, policy: str = "csp",
    unreported: str = "prior", node_limit: int = NODE_LIMIT, source: IncidentSource | None = None,
    tick: float = 1.0, horizon: float | None = None, reposition_interval: float = 300.0,
    reposition: RepositionHook | None = None,
) -> SimulationResult:
    """@brief Run one day: release incidents tick by tick and allocate the pending pool.
    @param scenario The scenario (city, responders, shifts; its incidents are replayed if source is None).
    @param tau Blocked threshold.
    @param unobserved_traffic Multiplier for roads without traffic observations.
    @param policy "csp" or "greedy".
    @param unreported "prior" or "open" (see cost_model.edge_costs).
    @param node_limit CSP node limit per round.
    @param source Where incidents come from; default CsvReplay(scenario.incidents).
    @param tick Step size (s).
    @param horizon Last simulated time; default 43200 s (or the last CSV timestamp if later).
    @param reposition_interval Seconds between calls of the reposition hook.
    @param reposition The reposition hook; None = policy "none" (stay where the last job ended).
    @return The SimulationResult.
    @exception ValueError For an unknown policy or a non-positive tick.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, choose from {sorted(POLICIES)}")
    if tick <= 0:
        raise ValueError(f"tick must be positive, got {tick}")
    if source is None:
        source = CsvReplay(scenario.incidents)
    if horizon is None:
        horizon = max(HORIZON, source.last_timestamp if isinstance(source, CsvReplay) else 0.0)
    costs = edge_costs(scenario, tau=tau, unobserved_traffic=unobserved_traffic,
                       unreported=unreported)  # once, t = 0
    routes = RouteCache(scenario, costs)  # ONE route cache per simulation: costs are static (D8)
    shift_starts = sorted({s for ivs in scenario.shifts.values() for s, _ in ivs})
    states = initial_states(scenario)
    assignments: list[Assignment] = []
    released: list[Incident] = []
    pending: list[Incident] = []
    rounds: list[RoundStats] = []
    moves: list = []
    prev_t = -1.0  # so that free_at = 0 and a shift starting at 0 count as changes at t = 0
    k = 0
    while (t := k * tick) <= horizon:  # integer step count: no floating-point drift
        new = source.release_until(t)  # only incidents with timestamp <= t
        released.extend(new)
        pending.extend(new)
        # D6: retry only when something changed since the previous step.
        changed = bool(new) \
            or any(prev_t < st.free_at <= t for st in states.values()) \
            or any(prev_t < s <= t for s in shift_starts)
        if pending and changed:
            # Only the PENDING incidents and the CURRENT states are passed: no look-ahead.
            if policy == "csp":
                done, missed, states, st = allocate(scenario, costs, t, pending, states, node_limit,
                                                    routes=routes)
            else:
                done, missed, states, st = greedy(scenario, costs, t, pending, states, routes=routes)
            assignments.extend(done)
            rounds.append(RoundStats(t, tuple(i.id for i in pending), st.nodes, st.hit_limit,
                                     st.late_weight, st.response_time, st.shared_responder))
            still = set(missed)
            pending = [i for i in pending if i.id in still]
        if reposition is not None and t > 0 and k % round(reposition_interval / tick) == 0:
            states, made = reposition(t, states, routes)
            moves.extend(made)
        prev_t = t
        k += 1
    return SimulationResult(policy, tau, unobserved_traffic, assignments,
                            sorted((i.id for i in pending), key=id_key), rounds, released, moves)

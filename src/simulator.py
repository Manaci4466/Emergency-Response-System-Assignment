"""@brief Phase 6a (A1) + Phase 3 (A2): online simulation with incident releases and a pending pool.

Tick loop t = 0, tick, 2*tick, ..., horizon (D6). At each step:
  1. release_until(t): newly released incidents join the PENDING pool (no clairvoyance: the planner
     never sees an incident before its timestamp);
  2. if the pool is not empty AND something changed since the last attempt (a release, a responder
     became free, a shift started), run ONE allocation round over all pending incidents with the
     current responder states; assigned incidents leave the pool, the rest wait for the next change;
  3. every reposition_interval seconds, call the reposition hook (D10, src/reposition.py) and apply
     its moves: location = waiting node, free_at = arrival. A dispatch during a move starts from the
     next node on the move path (allocation._Planner.option); the move is then SHORTENED here, so
     moves.json ends where the unit really turned off.
Nothing else can make a pending incident assignable: start = max(now, free_at) only grows, routes
are static (D8), and an option only becomes valid when its start enters a shift.
Assignments are committed immediately (D7). Edge costs are computed ONCE from the t = 0 beliefs and
one RouteCache serves the whole day (D8). The A1 timestamps are whole seconds, so tick = 1 gives
exactly the A1 rounds; every A1 incident was handled, so the pending pool never changes them.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from src.allocation import (NODE_LIMIT, Assignment, MoveInfo, ResponderState, RouteCache, allocate,
                            greedy, id_key, initial_states)
from src.cost_model import edge_costs
from src.data_loader import Incident, Scenario
from src.incident_source import CsvReplay, IncidentSource

POLICIES = {"csp": allocate, "greedy": greedy}
HORIZON = 43200.0  # one 12-hour day (s)

# Reposition hook: (t, states, released incidents, routes) -> planned moves (reposition.PlannedMove:
# responder_id, path, times). The simulator applies them.
RepositionHook = Callable[[float, dict[str, ResponderState], list[Incident], RouteCache], list]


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
    - moves: repositioning moves as written to moves.json ({responder_id, path, time, arrival}),
      shortened where a dispatch interrupted them.
    - cut_moves: number of moves interrupted by a dispatch (including those cut before they left
      their first node, which are not in moves).
    """
    policy: str
    tau: float
    unobserved_traffic: float
    assignments: list[Assignment]
    unhandled: list[str]
    rounds: list[RoundStats]
    released: list[Incident] = field(default_factory=list)
    moves: list = field(default_factory=list)
    cut_moves: int = 0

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
    moves: list[dict | None] = []  # None = a move interrupted before it left its first node
    cut_moves = 0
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
            states_before = states
            if policy == "csp":
                done, missed, states, st = allocate(scenario, costs, t, pending, states, node_limit,
                                                    routes=routes)
            else:
                done, missed, states, st = greedy(scenario, costs, t, pending, states, routes=routes)
            assignments.extend(done)
            cut_moves += _shorten_interrupted_moves(done, states_before, moves)
            rounds.append(RoundStats(t, tuple(i.id for i in pending), st.nodes, st.hit_limit,
                                     st.late_weight, st.response_time, st.shared_responder))
            still = set(missed)
            pending = [i for i in pending if i.id in still]
        if reposition is not None and t > 0 and k % round(reposition_interval / tick) == 0:
            for mv in reposition(t, states, list(released), routes):
                states = {**states, mv.responder_id: ResponderState(
                    mv.path[-1], mv.times[-1], MoveInfo(mv.path, mv.times, len(moves)))}
                moves.append({"responder_id": mv.responder_id, "path": list(mv.path),
                              "time": mv.times[0], "arrival": mv.times[-1]})
        prev_t = t
        k += 1
    return SimulationResult(policy, tau, unobserved_traffic, assignments,
                            sorted((i.id for i in pending), key=id_key), rounds, released,
                            [m for m in moves if m is not None], cut_moves)


def _shorten_interrupted_moves(done: list[Assignment], before: dict[str, ResponderState],
                               moves: list[dict | None]) -> int:
    """@brief Cut every move that a new assignment interrupted at the node where the unit turned off.

    A responder whose state before the round was a move still under way (start < its arrival) left
    from path[k] at times[k] (allocation._Planner.option); its move record now ends there.
    @param done The round's assignments.
    @param before Responder states before the round.
    @param moves The moves list (changed in place; None = nothing left of the move).
    @return The number of moves cut.
    """
    cut = 0
    first: dict[str, Assignment] = {}
    for a in sorted(done, key=lambda a: a.start):  # only a responder's FIRST new job can interrupt
        first.setdefault(a.responder_id, a)
    for a in first.values():
        st = before[a.responder_id]
        if st.move is None or a.start >= st.free_at or moves[st.move.index] is None:
            continue  # not moving at the dispatch
        cut += 1
        k = st.move.times.index(a.start)
        if k == 0:
            moves[st.move.index] = None  # interrupted before it left: nothing moved
        else:
            moves[st.move.index] = {**moves[st.move.index], "path": list(st.move.path[:k + 1]),
                                    "arrival": st.move.times[k]}
    return cut

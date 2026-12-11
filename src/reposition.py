"""@brief Phase 6 (A2): where idle responders wait, driven by a demand forecast (design decision D10).

Every reposition_interval seconds, for each vehicle type separately:
  1. idle units = on duty, free (free_at <= t) and not moving (a move ends at free_at, so free_at <= t
     also means the move is over);
  2. the forecast for that type in the 6 districts becomes TARGET numbers of idle units per district,
     proportional to the forecast, rounded with the largest-remainder method (so they sum to the
     number of idle units);
  3. a unit already in a district that still needs units keeps its place; the remaining units and
     places are matched greedily, shortest travel time to the district's waiting node first;
  4. a unit moves only if its target district differs from its current one and the trip to the
     waiting node takes at most max_move seconds.
tod, persistence, linear and mlp use this SAME rule; only the forecaster differs. The rule only decides
WHERE idle units wait; who is sent to an incident is still decided by the CSP.
The forecaster only receives incidents released so far (no-leakage rule 1).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.allocation import ResponderState, RouteCache, id_key, location_at
from src.data_loader import Incident, Scenario
from src.districts import N_DISTRICTS, DemandMap
from src.duty import on_duty
from src.forecasters import Forecaster

MAX_MOVE = 900.0  # seconds
INTERVAL = 300.0  # seconds


@dataclass(frozen=True)
class PlannedMove:
    """@brief A move decided by the repositioning rule.

    @par Fields
    - responder_id: the unit.
    - path: route from its location to the waiting node.
    - times: the time at which it reaches each node of path (times[0] = t).
    """
    responder_id: str
    path: tuple[str, ...]
    times: tuple[float, ...]


def largest_remainder(weights: Sequence[float], n: int) -> list[int]:
    """@brief Split n units over the weights proportionally, rounding by largest remainder.
    @param weights Non-negative weights (here: forecast demand per district).
    @param n Number of units.
    @return Integers that sum to n (all 0 if every weight is 0); ties go to the lower index.
    """
    total = sum(weights)
    if total <= 0 or n == 0:
        return [0] * len(weights)
    quotas = [n * w / total for w in weights]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda d: (-(quotas[d] - counts[d]), d))
    for d in order[: n - sum(counts)]:
        counts[d] += 1
    return counts


class Repositioner:
    """@brief The reposition hook of the simulator: (t, states, released, routes) -> planned moves."""

    def __init__(self, scenario: Scenario, forecaster: Forecaster, dm: DemandMap,
                 waiting: Sequence[str], max_move: float = MAX_MOVE) -> None:
        """@brief Prepare the rule for one city.
        @param scenario The city (responders, shifts).
        @param forecaster Any forecaster with predict(released, t) -> 18 values.
        @param dm Public district / vehicle-type tables.
        @param waiting Waiting node per district (districts.waiting_nodes).
        @param max_move Longest allowed trip (s).
        """
        self.scenario = scenario
        self.forecaster = forecaster
        self.dm = dm
        self.waiting = list(waiting)
        self.max_move = max_move
        self.vtype = {r.id: r.type for r in scenario.responders}
        self.base = {r.id: r.start_location for r in scenario.responders}

    def __call__(self, t: float, states: dict[str, ResponderState], released: Sequence[Incident],
                 routes: RouteCache) -> list[PlannedMove]:
        """@brief Decide the moves at time t.
        @param t Current time (s).
        @param states Current responder states.
        @param released Incidents released so far (only these reach the forecaster).
        @param routes The simulation's route cache.
        @return The planned moves (the simulator applies them).
        """
        forecast = self.forecaster.predict([i for i in released if i.timestamp <= t], t)
        moves: list[PlannedMove] = []
        for vt in self.dm.vehicle_types:
            idle = sorted((rid for rid, st in states.items() if self.vtype[rid] == vt
                           and on_duty(self.scenario.shifts, rid, t) and st.free_at <= t), key=id_key)
            demand = [max(0.0, forecast[self.dm.cell(d, vt)]) for d in range(N_DISTRICTS)]
            target = largest_remainder(demand, len(idle))
            if not any(target):
                continue  # no forecast demand for this type: everyone stays
            where = {rid: location_at(self.scenario, self.base[rid], rid, states[rid], t) for rid in idle}
            assigned = self._match(idle, target, where, routes)
            for rid, d in assigned.items():
                here = where[rid]
                if self.dm.district_of[here] == d:
                    continue  # already in its target district: keeps its place
                route = routes.route(here, self.waiting[d])
                if route is None or route[1] > self.max_move:
                    continue  # too far (or unreachable): stays where it is
                moves.append(PlannedMove(rid, tuple(route[0]), self._node_times(route[0], t, routes)))
        return moves

    def _match(self, idle: list[str], target: list[int], where: dict[str, str],
               routes: RouteCache) -> dict[str, int]:
        """@brief Units -> target districts: stay if your district needs you, else greedy by travel time.
        @param idle Idle unit ids (one vehicle type).
        @param target Target number of units per district.
        @param where Current node of every idle unit (base after a shift change, D5).
        @param routes Route cache.
        @return Unit id -> district.
        """
        need = list(target)
        assigned: dict[str, int] = {}
        for rid in idle:  # a unit already in a district that still needs units keeps its place
            d = self.dm.district_of[where[rid]]
            if need[d] > 0:
                need[d] -= 1
                assigned[rid] = d
        free = [rid for rid in idle if rid not in assigned]
        pairs = []
        for rid in free:
            for d in range(N_DISTRICTS):
                if need[d] > 0:
                    r = routes.route(where[rid], self.waiting[d])
                    pairs.append((math.inf if r is None else r[1], id_key(rid), d, rid))
        for _time, _key, d, rid in sorted(pairs):  # greedy: shortest trips first
            if rid not in assigned and need[d] > 0:
                need[d] -= 1
                assigned[rid] = d
        return assigned

    @staticmethod
    def _node_times(path: Sequence[str], t: float, routes: RouteCache) -> tuple[float, ...]:
        """@brief Time at which each node of the path is reached when leaving at t.
        @param path The route.
        @param t Departure time.
        @param routes The route cache (its edge costs).
        @return Cumulative times, starting with t.
        """
        times = [t]
        for a, b in zip(path, path[1:]):
            times.append(times[-1] + routes.costs[(a, b)].cost)
        return tuple(times)

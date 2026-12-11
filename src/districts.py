"""@brief Phase 5 (A2): districts, waiting nodes and vehicle-type demand (design decision D9).

Everything here is computed from PUBLIC data only (city graph, responders.csv, the A1 cost model), so
the forecaster and the planner may use it at any time (no-leakage rule 1).
  - District: a 3 x 2 grid over the bounding box of the node coordinates. Number = row * 3 + column,
    row 0 = the lower y half, column 0 = the lowest x third (each district has 25 nodes here).
  - Waiting node of a district: its node with the lowest mean expected travel time FROM that node to
    the other nodes of the district, on directed roads (A1 cost model, tau 0.5, A*).
  - Vehicle-type demand: every skill maps to the vehicle type that holds it most often in
    responders.csv (ties: alphabetical); an incident adds 1 for each DISTINCT vehicle type among its
    skills.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.cost_model import edge_costs
from src.data_loader import Incident, Scenario
from src.search import astar

COLUMNS, ROWS = 3, 2
N_DISTRICTS = COLUMNS * ROWS


@dataclass(frozen=True)
class DemandMap:
    """@brief Public lookup tables that turn incidents into (district, vehicle type) demand.

    @par Fields
    - district_of: node id -> district number (0..5).
    - vehicle_types: the vehicle types, sorted (output order).
    - type_of_skill: skill -> vehicle type that holds it most often.
    """
    district_of: dict[str, int]
    vehicle_types: tuple[str, ...]
    type_of_skill: dict[str, str]

    @property
    def size(self) -> int:
        """@brief Number of (district, vehicle type) cells = 6 x 3 = 18.
        @return The size.
        """
        return N_DISTRICTS * len(self.vehicle_types)

    def cell(self, district: int, vehicle_type: str) -> int:
        """@brief Index of a (district, vehicle type) cell in an 18-value vector.
        @param district District number.
        @param vehicle_type Vehicle type.
        @return district * n_types + type index.
        """
        return district * len(self.vehicle_types) + self.vehicle_types.index(vehicle_type)

    def cells(self, inc: Incident) -> list[int]:
        """@brief The cells an incident adds 1 to: one per distinct vehicle type among its skills.
        @param inc The incident.
        @return Cell indices.
        """
        d = self.district_of[inc.location]
        return [self.cell(d, vt) for vt in sorted({self.type_of_skill[s] for s in inc.required_skills})]


def districts(scenario: Scenario) -> dict[str, int]:
    """@brief Node id -> district number on a 3 x 2 grid over the bounding box.
    @param scenario The city.
    @return The mapping.
    """
    xs = [n.x for n in scenario.nodes.values()]
    ys = [n.y for n in scenario.nodes.values()]
    x0, y0 = min(xs), min(ys)
    w, h = (max(xs) - x0) / COLUMNS, (max(ys) - y0) / ROWS
    result = {}
    for n in scenario.nodes.values():
        col = min(int((n.x - x0) / w), COLUMNS - 1)  # the maximum coordinate belongs to the last cell
        row = min(int((n.y - y0) / h), ROWS - 1)
        result[n.id] = row * COLUMNS + col
    return result


def skill_vehicle_types(scenario: Scenario) -> dict[str, str]:
    """@brief Skill -> the vehicle type that holds it most often (ties: alphabetical).
    @param scenario The city (responders).
    @return The mapping.
    """
    holders: dict[str, Counter] = {}
    for r in scenario.responders:
        for s in r.capabilities:
            holders.setdefault(s, Counter())[r.type] += 1
    return {s: min(c, key=lambda vt: (-c[vt], vt)) for s, c in sorted(holders.items())}


def demand_map(scenario: Scenario) -> DemandMap:
    """@brief Build the DemandMap of a city.
    @param scenario The city.
    @return The DemandMap.
    """
    return DemandMap(districts(scenario), tuple(sorted({r.type for r in scenario.responders})),
                     skill_vehicle_types(scenario))


def waiting_nodes(scenario: Scenario, tau: float = 0.5) -> list[str]:
    """@brief Per district, the node with the lowest mean expected travel time FROM it to the
    district's other nodes (directed roads; unreachable = infinite; ties: node id).
    @param scenario The city.
    @param tau Blocked threshold of the cost model.
    @return Waiting node per district number.
    """
    costs = edge_costs(scenario, tau=tau)
    of = districts(scenario)
    result = []
    for d in range(N_DISTRICTS):
        members = sorted(n for n in of if of[n] == d)

        def mean_time(a: str) -> float:
            times = [astar(scenario, costs, a, b) for b in members if b != a]
            return sum(r[1] if r else float("inf") for r in times) / len(times)

        result.append(min(members, key=lambda n: (mean_time(n), n)))
    return result


def demand_counts(dm: DemandMap, incidents: Sequence[Incident], start: float, end: float) -> list[int]:
    """@brief Demand per cell of the incidents with start <= timestamp < end.
    @param dm The DemandMap.
    @param incidents Incidents (any order).
    @param start Window start (s, inclusive).
    @param end Window end (s, exclusive).
    @return 18 counts.
    """
    counts = [0] * dm.size
    for inc in incidents:
        if start <= inc.timestamp < end:
            for c in dm.cells(inc):
                counts[c] += 1
    return counts


if __name__ == "__main__":
    from src.data_loader import load_city
    from src.incident_source import GENERATOR_DIR
    city = load_city(GENERATOR_DIR / "city")
    dm = demand_map(city)
    print("Skill -> vehicle type:")
    for s, vt in dm.type_of_skill.items():
        print(f"  {s:<20} {vt}")
    print("Waiting node per district:", ", ".join(f"{d}: {n}" for d, n in enumerate(waiting_nodes(city))))

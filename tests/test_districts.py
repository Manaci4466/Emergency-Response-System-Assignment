"""Phase 5 (A2) tests: districts, waiting nodes, vehicle-type demand."""
from collections import Counter

from src.data_loader import Incident, load_city
from src.districts import demand_counts, demand_map, districts, waiting_nodes
from src.incident_source import GENERATOR_DIR

CITY = load_city(GENERATOR_DIR / "city")
DM = demand_map(CITY)


def test_25_nodes_per_district_and_known_bases() -> None:
    of = districts(CITY)
    assert sorted(Counter(of.values()).items()) == [(d, 25) for d in range(6)]
    # CLAUDE.md known values: 0 = H1, P1; 1 = H2, P2; 2 = F3, P3; 3 = F1; 4 = F2; 5 = H3
    assert {b: of[b] for b in ["H1", "P1", "H2", "P2", "F3", "P3", "F1", "F2", "H3"]} == \
        {"H1": 0, "P1": 0, "H2": 1, "P2": 1, "F3": 2, "P3": 2, "F1": 3, "F2": 4, "H3": 5}


def test_waiting_nodes_lie_in_their_district() -> None:
    of = districts(CITY)
    nodes = waiting_nodes(CITY)
    assert [of[n] for n in nodes] == list(range(6))
    print("\nwaiting nodes:", nodes)


def test_skill_to_vehicle_type_and_incident_demand() -> None:
    t = DM.type_of_skill
    assert t["Medical emergency"] == "Ambulance" and t["Rescue"] == "FireTruck"
    assert t["Security"] == "PoliceUnit" and t["First aid"] == "Ambulance"
    assert DM.vehicle_types == ("Ambulance", "FireTruck", "PoliceUnit") and DM.size == 18
    # two skills of two vehicle types -> 1 for each type; two skills of ONE type -> 1 in total
    both = Incident("I1", "H1", "High", 100.0, "Medical emergency;Rescue", 0.0, 1.0)
    same = Incident("I2", "H1", "High", 100.0, "CPR;First aid", 0.0, 1.0)
    assert DM.cells(both) == [DM.cell(0, "Ambulance"), DM.cell(0, "FireTruck")]
    assert DM.cells(same) == [DM.cell(0, "Ambulance")]
    counts = demand_counts(DM, [both, same], 0.0, 1.0)
    assert sum(counts) == 3 and counts[DM.cell(0, "Ambulance")] == 2
    assert demand_counts(DM, [both], 0.0, 0.0) == [0] * 18  # window [start, end) is half-open

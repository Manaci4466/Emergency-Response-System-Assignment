"""Phase 1 tests: the loader reads every scenario correctly."""
import shutil
from pathlib import Path

import pytest

from src.data_loader import load_reports, load_responders, load_scenario

SCENARIOS = Path(__file__).resolve().parent.parent / "Scenarios"


# Expected counts (nodes, roads, responders, incidents) from CLAUDE.md
@pytest.mark.parametrize(
    "name, counts",
    [("small", (5, 14, 4, 7)), ("medium", (12, 30, 10, 12)), ("large", (26, 60, 10, 20))],
)
def test_counts(name: str, counts: tuple[int, int, int, int]) -> None:
    s = load_scenario(SCENARIOS / name)
    assert (len(s.nodes), len(s.roads), len(s.responders), len(s.incidents)) == counts


def test_small_details() -> None:
    s = load_scenario(SCENARIOS / "small")

    # capabilities are split on ';'
    r1 = next(r for r in s.responders if r.id == "R1")
    assert r1.capabilities == {"Fire suppression", "Rescue"}
    r4 = next(r for r in s.responders if r.id == "R4")
    assert not r4.available and r4.time_until_available == 10.0

    # incidents: absolute deadline, numbers parsed as float
    i5 = next(i for i in s.incidents if i.id == "I5")
    assert (i5.location, i5.priority, i5.deadline, i5.timestamp, i5.time_required) == (
        "N1", "High", 200.0, 50.0, 20.0,
    )

    # roads are directed: both directions exist as separate objects
    assert ("H1", "N1") in s.roads and ("N1", "H1") in s.roads
    assert s.roads[("H1", "N1")].distance == 458.0
    assert s.roads[("H1", "N1")].speed == 15.0

    # reports: 3 per reported road, grouped per DIRECTED road (blank lines skipped)
    assert [r.reported_status for r in s.reports[("N1", "N2")]] == ["Blocked", "Blocked", "Congested"]
    assert [r.reported_status for r in s.reports[("N2", "N1")]] == ["Congested"] * 3
    assert all(r.weather == "Rain" for r in s.reports[("N1", "N2")])

    # traffic observations: separate ordered sequence per directed road
    assert s.traffic_obs[("H1", "N1")][:4] == ["Low", "Low", "Low", "Medium"]
    assert s.traffic_obs[("N1", "H1")][2] == "Medium"
    assert len(s.traffic_obs[("H1", "N1")]) == 10

    # CPT orientation: OUTER key = true status, inner = reported status.
    # A diagonal entry like Police[Blocked][Blocked] reads the same whichever key is outer,
    # and the Citizen table is symmetric, so checks on those can never detect a flipped table.
    # Police is asymmetric: P(report Congested | true Open) = 0.06, but flipped it would be 0.08.
    police = s.road_model.report_given_status["Police"]
    assert police["Open"]["Congested"] == 0.06
    assert police["Congested"]["Open"] == 0.08
    # Same idea for the HMM tables (outer key = current / true state):
    assert s.traffic_model.transition["Low"]["Medium"] == 0.18  # flipped: 0.15
    assert s.traffic_model.emission["Low"]["Medium"] == 0.14  # flipped: 0.10
    assert s.traffic_model.initial["Low"] == 0.60

    # adjacency list contains exactly the roads leaving each node
    assert all(road.source == n for n, roads in s.out_edges.items() for road in roads)
    assert sum(len(v) for v in s.out_edges.values()) == len(s.roads)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    f = tmp_path / "responders.csv"
    f.write_text(
        "responder_id,type,start_location,capabilities,availability,time_until_available\n"
        "\n"
        "R1,FireTruck,N1,Fire suppression; Rescue ,Available,0\n"
        "\n"
        ",,,,,\n"
    )
    responders = load_responders(f)
    assert len(responders) == 1
    assert responders[0].capabilities == {"Fire suppression", "Rescue"}


def test_reports_must_share_weather(tmp_path: Path) -> None:
    f = tmp_path / "road_reports.csv"
    header = "from,to,weather,source,reported_status\n"
    f.write_text(header + "N1,N2,Rain,Citizen,Blocked\nN1,N2,Storm,Police,Blocked\n")
    with pytest.raises(ValueError, match="weather"):
        load_reports(f)
    # Different weather on the OPPOSITE direction is fine: roads are directed.
    f.write_text(header + "N1,N2,Rain,Citizen,Blocked\nN2,N1,Storm,Police,Blocked\n")
    assert len(load_reports(f)) == 2


@pytest.mark.parametrize(
    "file, old, new, message",
    [
        ("road_reports.csv", "N1,N2,Rain,Citizen,Blocked", "N1,N2,Rain,Citizen,Blockd", "status"),
        ("road_reports.csv", "Rain", "Rainy", "weather"),
        ("observed_traffic.csv", "1,H1,N1,Low", "1,H1,N1,Lw", "level"),
    ],
)
def test_unknown_values_fail_at_load_time(
    tmp_path: Path, file: str, old: str, new: str, message: str
) -> None:
    folder = tmp_path / "small"
    shutil.copytree(SCENARIOS / "small", folder)
    path = folder / file
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        load_scenario(folder)


def test_observation_numbers_must_be_consecutive(tmp_path: Path) -> None:
    """1, 2, 4 has a gap: the HMM would silently treat observation 4 as the next time step."""
    from src.data_loader import load_traffic_observations
    f = tmp_path / "observed_traffic.csv"
    header = "observation_nr,from,to,traffic_observation\n"
    f.write_text(header + "1,N1,N2,Low\n2,N1,N2,Low\n4,N1,N2,High\n")
    with pytest.raises(ValueError, match="not numbered 1..n"):
        load_traffic_observations(f)
    # out of order in the file is fine: they are sorted by observation_nr
    f.write_text(header + "2,N1,N2,High\n1,N1,N2,Low\n3,N1,N2,Medium\n")
    assert load_traffic_observations(f)[("N1", "N2")] == ["Low", "High", "Medium"]


# ---------------------------------------------------------------- Assignment 2 (Phase 1)

CITY = Path(__file__).resolve().parent.parent / "generator" / "city"
SHIFTS_HEADER = "responder_id,shift_start,shift_end\n"


def test_a2_city_counts() -> None:
    """The provided A2 city (CLAUDE.md known values); load_city needs no incidents.csv."""
    from src.data_loader import load_city
    city = load_city(CITY)
    assert (len(city.nodes), len(city.roads), len(city.responders)) == (150, 558, 30)
    assert sum(len(v) for v in city.shifts.values()) == 70
    assert city.incidents == []
    assert set(city.shifts) == {r.id for r in city.responders}
    assert city.shifts["R4"] == ((0.0, 3600.0), (10800.0, 25200.0), (32400.0, 43200.0))


def test_required_skills_split() -> None:
    from src.data_loader import Incident
    inc = Incident("I1", "N1", "High", 100.0, "First aid;Rescue", 0.0, 10.0)
    assert inc.required_skills == {"First aid", "Rescue"}
    assert inc.required_capability == "First aid;Rescue"  # raw string kept for output
    assert Incident("I2", "N1", "Low", 1.0, " CPR ; ", 0.0, 1.0).required_skills == {"CPR"}


def test_a1_scenarios_are_always_on_duty() -> None:
    """No shifts.csv -> every responder has the single shift [0, inf)."""
    import math
    s = load_scenario(SCENARIOS / "small")
    assert s.shifts == {r.id: ((0.0, math.inf),) for r in s.responders}
    assert all(len(i.required_skills) == 1 for i in s.incidents)


@pytest.mark.parametrize(
    "rows, message",
    [
        ("R1,100,100\n", "start >= end"),
        ("R1,200,100\n", "start >= end"),
        ("R9,0,100\n", "unknown responder"),
        ("R1,0,100\nR1,50,150\n", "overlapping"),
        ("R1,50,150\nR1,0,100\n", "overlapping"),  # unsorted in the file: still detected
    ],
)
def test_malformed_shifts_raise(tmp_path: Path, rows: str, message: str) -> None:
    from src.data_loader import load_shifts
    f = tmp_path / "shifts.csv"
    f.write_text(SHIFTS_HEADER + rows)
    with pytest.raises(ValueError, match=message):
        load_shifts(f, ["R1", "R2"])


def test_shifts_sorted_touching_and_missing(tmp_path: Path) -> None:
    from src.data_loader import load_shifts
    f = tmp_path / "shifts.csv"
    f.write_text(SHIFTS_HEADER + "\nR1,100,200\nR1,0,100\n")  # touching is fine, blank line skipped
    with pytest.warns(UserWarning, match="R2"):  # R2 has no rows: never on duty, with a warning
        shifts = load_shifts(f, ["R1", "R2"])
    assert shifts == {"R1": ((0.0, 100.0), (100.0, 200.0)), "R2": ()}


def test_shifts_csv_is_loaded_by_load_scenario(tmp_path: Path) -> None:
    folder = tmp_path / "small"
    shutil.copytree(SCENARIOS / "small", folder)
    (folder / "shifts.csv").write_text(SHIFTS_HEADER + "R1,0,10\nR2,0,10\nR3,0,10\nR4,5,10\n")
    assert load_scenario(folder).shifts["R4"] == ((5.0, 10.0),)

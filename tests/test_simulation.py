"""Phase 6 tests: online simulation, statistics and run.py end to end."""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.allocation import Assignment
from src.data_loader import Incident, load_scenario
from src.simulator import simulate
from src.statistics import compute_statistics, format_statistics

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "Scenarios"
NAMES = ["small", "medium", "large"]


def test_no_clairvoyance() -> None:
    """Changing a FUTURE incident (small I7, t = 60) must not change any earlier assignment."""
    s = load_scenario(SCENARIOS / "small")
    before = simulate(s)

    i7 = next(i for i in s.incidents if i.id == "I7")
    assert i7.timestamp == 60
    changed = dataclasses.replace(i7, location="N3", priority="Critical", deadline=70.0,
                                  required_capability="First aid")
    s.incidents = [changed if i.id == "I7" else i for i in s.incidents]
    after = simulate(s)

    timestamp = {i.id: i.timestamp for i in s.incidents}
    early = lambda res: [a for a in res.assignments if timestamp[a.incident_id] < 60]  # noqa: E731
    assert early(before) and early(before) == early(after)
    # sanity: the change really mattered for I7 itself, otherwise this test proves nothing
    i7_before = next(a for a in before.assignments if a.incident_id == "I7")
    i7_after = next(a for a in after.assignments if a.incident_id == "I7")
    assert i7_before != i7_after


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("policy", ["csp", "greedy"])
def test_every_incident_handled_or_unhandled_once(name: str, policy: str) -> None:
    s = load_scenario(SCENARIOS / name)
    res = simulate(s, policy=policy)
    assigned = [a.incident_id for a in res.assignments]
    assert len(assigned) == len(set(assigned))  # nobody assigned twice
    assert sorted(assigned + res.unhandled) == sorted(i.id for i in s.incidents)
    assert all(a.start >= next(i.timestamp for i in s.incidents if i.id == a.incident_id)
               for a in res.assignments)  # nothing starts before the incident is known


def test_statistics_hand_made() -> None:
    incidents = [
        Incident("I1", "A", "Critical", 50.0, "x", 10.0, 5.0),  # on time: arrival 30
        Incident("I2", "B", "High", 40.0, "x", 0.0, 5.0),  # late: arrival 60
        Incident("I3", "C", "Low", 100.0, "x", 20.0, 5.0),  # unhandled
    ]
    assignments = [
        Assignment("R1", "I1", ("A",), 10.0, 30.0, 35.0, False),
        Assignment("R1", "I2", ("A", "B"), 35.0, 60.0, 65.0, True),
    ]
    st = compute_statistics(incidents, assignments, ["I3"])
    assert st.handled == 2 and st.responders_used == 1
    assert st.avg_response_time == pytest.approx(((30 - 10) + (60 - 0)) / 2)  # handled only: 40
    assert st.on_time == 1
    assert st.deadlines_met_pct == pytest.approx(100 / 3)  # 1 / ALL 3, unhandled counts as missed
    assert st.late == [("I2", pytest.approx(20.0))]
    assert st.unhandled == ["I3"]
    assert st.per_priority["Low"].handled == 0
    assert st.weighted_missed == 4 + 1  # I2 late (High 4) + I3 unhandled (Low 1)
    assert st.critical_on_time == "1/1"
    text = format_statistics(st)
    assert text.splitlines()[:6] == [
        "System statistics:", "",
        " * 2 incidents handled",
        " * 1 responders used",
        " * Average response time: 40.0 s",
        " * Deadlines met: 33.3%",
    ]
    assert "EXPECTED times" in text
    assert " * Critical on time: 1/1" in text
    assert " * Priority-weighted missed (late or unhandled): 5" in text


@pytest.mark.parametrize("name", NAMES)
def test_run_py_end_to_end(name: str, tmp_path: Path) -> None:
    out = tmp_path / name
    proc = subprocess.run(
        [sys.executable, "run.py", str(SCENARIOS / name), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert name in proc.stdout
    plan = json.loads((out / "plan.json").read_text())
    assert isinstance(plan, list) and plan
    for entry in plan:
        assert set(entry) == {"responder_id", "incident_id", "path", "time"}
        assert isinstance(entry["responder_id"], str) and isinstance(entry["incident_id"], str)
        assert isinstance(entry["path"], list) and all(isinstance(n, str) for n in entry["path"])
        assert isinstance(entry["time"], (int, float))
    assert [e["time"] for e in plan] == sorted(e["time"] for e in plan)
    stats = (out / "statistics.txt").read_text()
    assert stats.startswith("System statistics:")


def test_node_limit_hit_is_flagged_and_nothing_vanishes(tmp_path: Path) -> None:
    s = load_scenario(SCENARIOS / "small")
    res = simulate(s, node_limit=1)  # too small to finish even one plan in the 4-incident round
    assert 0.0 in res.limit_rounds
    assigned = [a.incident_id for a in res.assignments]
    assert sorted(assigned + res.unhandled) == sorted(i.id for i in s.incidents)  # greedy fallback

    out = tmp_path / "small"
    proc = subprocess.run([sys.executable, "run.py", str(SCENARIOS / "small"), "--out", str(out),
                           "--node-limit", "1"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "WARNING: CSP node limit (1) hit" in proc.stdout
    assert "WARNING: CSP node limit (1) hit" in (out / "statistics.txt").read_text()
    # with the default limit there is no warning
    assert simulate(s).limit_rounds == []


def test_heuristic_is_mentioned_in_statistics(tmp_path: Path) -> None:
    out = tmp_path / "small"
    subprocess.run([sys.executable, "run.py", str(SCENARIOS / "small"), "--out", str(out)],
                   cwd=ROOT, capture_output=True, text=True, check=True)
    assert " * Route search: A*, h = straight-line distance / 30 m/s" in (out / "statistics.txt").read_text()


@pytest.mark.parametrize("option, value", [
    ("--tau", "0"), ("--tau", "1.5"), ("--tau", "-0.2"),
    ("--unobserved-traffic", "0.8"), ("--node-limit", "0"),
])
def test_run_py_rejects_invalid_options(option: str, value: str, tmp_path: Path) -> None:
    proc = subprocess.run([sys.executable, "run.py", str(SCENARIOS / "small"), "--out",
                           str(tmp_path / "x"), option, value],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2  # argparse usage error
    assert option in proc.stderr and "must be" in proc.stderr
    assert not (tmp_path / "x").exists()  # nothing was written


def test_run_py_accepts_boundary_options(tmp_path: Path) -> None:
    subprocess.run([sys.executable, "run.py", str(SCENARIOS / "small"), "--out", str(tmp_path / "x"),
                    "--tau", "1", "--unobserved-traffic", "1", "--node-limit", "1"],
                   cwd=ROOT, capture_output=True, text=True, check=True)


# ---------------------------------------------------------------- Assignment 2 (Phase 3)



from src.data_loader import Scenario, load_city, load_incidents
from src.incident_source import GENERATOR_DIR, CsvReplay, GeneratorSource
from src.statistics import compute_day_statistics

CITY = load_city(GENERATOR_DIR / "city")
DAY0 = None  # the incidents of seed 42, training day 0, loaded once


def day0() -> list[Incident]:
    global DAY0
    if DAY0 is None:
        src = GeneratorSource(42, "training", 0)
        DAY0 = src.release_until(43200)
    return list(DAY0)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("policy", ["csp", "greedy"])
def test_a1_golden_outputs_are_byte_identical(name: str, policy: str, tmp_path: Path) -> None:
    """The committed A1 results (results/<name>-<policy>/) must be reproduced exactly."""
    out = tmp_path / name
    subprocess.run([sys.executable, "run.py", str(SCENARIOS / name), "--policy", policy,
                    "--out", str(out)], cwd=ROOT, capture_output=True, text=True, check=True)
    for f in ("plan.json", "statistics.txt"):
        assert (out / f).read_text() == (ROOT / "results" / f"{name}-{policy}" / f).read_text(), f


def test_csv_replay_and_generator_give_the_same_plan(tmp_path: Path) -> None:
    from tests.test_incident_source import generated_csv
    folder = generated_csv(tmp_path)
    csv_run = simulate(CITY, source=CsvReplay(load_incidents(folder / "incidents.csv")))
    gen_run = simulate(CITY, source=GeneratorSource(42, "training", 0))
    assert csv_run.assignments == gen_run.assignments
    assert csv_run.unhandled == gen_run.unhandled
    assert len(csv_run.released) == 420


def test_no_clairvoyance_on_a_generated_day() -> None:
    """Change every incident after T: all assignments that start at or before T stay identical."""
    T = 20000.0
    original = day0()
    future = {i.id for i in original if i.timestamp > T}
    changed = [dataclasses.replace(i, location="N1", priority="Critical", deadline=i.timestamp + 240,
                                   required_capability="Medical emergency;Rescue")
               if i.id in future else i for i in original]
    before = simulate(CITY, source=CsvReplay(original))
    after = simulate(CITY, source=CsvReplay(changed))
    early = lambda res: [a for a in res.assignments if a.start <= T]  # noqa: E731
    assert len(early(before)) > 100 and early(before) == early(after)
    assert before.assignments != after.assignments  # the change really mattered later on


def test_incident_without_on_duty_holder_waits_for_the_shift() -> None:
    """R4 is off duty in [3600, 10800): an incident at 5000 waits in the pool until 10800 (D6)."""
    r4 = next(r for r in CITY.responders if r.id == "R4")
    s = Scenario(CITY.nodes, CITY.roads, [r4], [], CITY.reports, CITY.traffic_obs, CITY.road_model,
                 CITY.traffic_model, shifts={"R4": CITY.shifts["R4"]})
    inc = Incident("I1", "N50", "High", 6000.0, sorted(r4.capabilities)[0], 5000.0, 600.0)
    res = simulate(s, source=CsvReplay([inc]))
    assert [r.time for r in res.rounds] == [5000.0, 10800.0]  # retried only when the shift starts
    (a,) = res.assignments
    assert a.start == 10800.0 and a.path[0] == r4.start_location and a.late
    assert res.unhandled == []


def test_day_statistics_hand_made() -> None:
    incidents = [Incident("I1", "A", "High", 100.0, "x;y", 0.0, 50.0),  # 2-member team, on time
                 Incident("I2", "B", "Low", 10.0, "x", 0.0, 50.0),  # late
                 Incident("I3", "C", "Low", 10.0, "y", 0.0, 50.0)]  # unhandled
    assignments = [Assignment("R1", "I1", ("A",), 0.0, 20.0, 130.0, False, 80.0),
                   Assignment("R2", "I1", ("B", "A"), 0.0, 80.0, 130.0, False, 80.0),
                   Assignment("R3", "I2", ("B",), 0.0, 30.0, 80.0, True)]
    shifts = {"R1": ((0.0, 100.0),), "R2": ((0.0, 1000.0),), "R3": ((0.0, 60.0),)}
    st = compute_statistics(incidents, assignments, ["I3"])
    assert st.handled == 2 and st.responders_used == 3
    assert st.avg_response_time == pytest.approx((80 + 30) / 2)  # TEAM arrival for I1
    day = compute_day_statistics(incidents, assignments, ["I3"], shifts)
    assert day.by_skills == {1: (0, 2), 2: (1, 1)}
    assert day.team_sizes == {1: 1, 2: 1}
    assert day.overtime == pytest.approx((130 - 100) + (80 - 60))  # R1 and R3 run past their shift
    assert day.unhandled_end == 1 and day.moves == 0
    with pytest.raises(ValueError, match="disagree"):
        compute_statistics(incidents, [assignments[0], dataclasses.replace(assignments[1],
                                                                            team_arrival=70.0)], [])


def test_run_py_generate_matches_folder(tmp_path: Path) -> None:
    from tests.test_incident_source import generated_csv
    folder = generated_csv(tmp_path)
    for args, out in ([str(folder)], "csv"), (["--generate", "--seed", "42", "--split", "training",
                                                "--day", "0"], "gen"):
        subprocess.run([sys.executable, "run.py", *args, "--out", str(tmp_path / out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert (tmp_path / "csv" / "plan.json").read_text() == (tmp_path / "gen" / "plan.json").read_text()
    assert json.loads((tmp_path / "gen" / "moves.json").read_text()) == []
    assert "Assignment 2 details:" in (tmp_path / "gen" / "statistics.txt").read_text()

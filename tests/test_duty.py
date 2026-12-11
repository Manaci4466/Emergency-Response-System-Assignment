"""Phase 1 (A2) tests: duty checks on half-open shifts [start, end)."""
import math
from pathlib import Path

from src.data_loader import load_city
from src.duty import next_shift_start, on_duty, shift_containing

CITY = Path(__file__).resolve().parent.parent / "generator" / "city"
SHIFTS = load_city(CITY).shifts


def test_boundaries_are_half_open() -> None:
    start, end = SHIFTS["R1"][0]
    assert on_duty(SHIFTS, "R1", start)
    assert not on_duty(SHIFTS, "R1", end)
    assert on_duty(SHIFTS, "R1", end - 0.001)


def test_r4_on_off_on() -> None:
    # R4: [0, 3600), [10800, 25200), [32400, 43200)
    assert on_duty(SHIFTS, "R4", 0)
    assert not on_duty(SHIFTS, "R4", 3600)
    assert on_duty(SHIFTS, "R4", 10800)


def test_shift_containing_and_next_start() -> None:
    assert shift_containing(SHIFTS, "R4", 0) == (0.0, 3600.0)
    assert shift_containing(SHIFTS, "R4", 20000) == (10800.0, 25200.0)
    assert shift_containing(SHIFTS, "R4", 5000) is None
    assert shift_containing(SHIFTS, "R4", -1) is None
    assert next_shift_start(SHIFTS, "R4", 0) == 10800.0  # strictly after t
    assert next_shift_start(SHIFTS, "R4", 5000) == 10800.0
    assert next_shift_start(SHIFTS, "R4", 10800) == 32400.0
    assert next_shift_start(SHIFTS, "R4", 40000) is None


def test_always_on_duty_and_never_on_duty() -> None:
    shifts = {"A": ((0.0, math.inf),), "B": ()}
    assert on_duty(shifts, "A", 0) and on_duty(shifts, "A", 1e9)
    assert next_shift_start(shifts, "A", 0) is None
    assert not on_duty(shifts, "B", 0) and next_shift_start(shifts, "B", 0) is None


def test_matches_brute_force_on_the_whole_roster() -> None:
    """Differential check: bisect-based on_duty == a plain scan, every 60 s of the day, every responder."""
    for rid, intervals in SHIFTS.items():
        for t in range(0, 43201, 60):
            assert on_duty(SHIFTS, rid, t) == any(s <= t < e for s, e in intervals), (rid, t)

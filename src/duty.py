"""@brief Phase 1 (A2): duty checks on the public shift roster (design decision D4).

ON DUTY means inside a shift [start, end): shift_start is included, shift_end is not. This is a
different question from FREE (no job or move in progress), which the simulator tracks. In the CSP a
job may only START while its responder is on duty; it is a unary constraint on the start time.
Pure functions: they only read the shifts mapping from data_loader (responder id -> sorted shifts).
"""
from __future__ import annotations

import bisect

from src.data_loader import Shift, Shifts


def shift_containing(shifts: Shifts, rid: str, t: float) -> Shift | None:
    """@brief The shift [start, end) of responder rid that contains time t.
    @param shifts Responder id -> sorted, non-overlapping shifts.
    @param rid Responder id (must be a key of shifts).
    @param t Time in seconds.
    @return (start, end), or None if rid is off duty at t.
    """
    intervals = shifts[rid]
    # Index of the last shift with start <= t; because shifts do not overlap, only it can contain t.
    i = bisect.bisect_right([start for start, _ in intervals], t) - 1
    if i >= 0 and t < intervals[i][1]:
        return intervals[i]
    return None


def on_duty(shifts: Shifts, rid: str, t: float) -> bool:
    """@brief Whether responder rid is on duty at time t (start <= t < end for one of its shifts).
    @param shifts Responder id -> sorted, non-overlapping shifts.
    @param rid Responder id.
    @param t Time in seconds.
    @return True if t lies inside one of rid's shifts.
    """
    return shift_containing(shifts, rid, t) is not None


def next_shift_start(shifts: Shifts, rid: str, t: float) -> float | None:
    """@brief Start of the first shift of rid that starts strictly after time t.

    Used for D5: a job that starts in one shift must finish before the next one starts.
    @param shifts Responder id -> sorted, non-overlapping shifts.
    @param rid Responder id.
    @param t Time in seconds.
    @return That start time, or None if no later shift exists (e.g. always on duty).
    """
    for start, _end in shifts[rid]:
        if start > t:
            return start
    return None

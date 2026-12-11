"""@brief Phase 5 (A2): forecaster inputs and targets, built from RELEASED incidents only (D12).

features(released, t) -> 80 values, using only incidents with timestamp <= t (and every window ends
before t, so an incident released exactly at t is not counted yet):
  - 72: demand per (district, vehicle type) in [t-15m, t), [t-30m, t), [t-60m, t), [t-120m, t);
  -  2: sin and cos of the time of day (period = one 12-hour simulated day, 43200 s);
  -  6: one-hot of the 2-hour clock block (0-2 h, ..., 10-12 h).
target(day, t) -> 18 values: demand per (district, vehicle type) in [t, t+60m). Only TRAINING days
supply targets (a later outcome on a historical day, allowed by the assignment).
One sample every 300 s for t in [1800, 39600].
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from src.data_loader import Incident
from src.districts import DemandMap, demand_counts

WINDOWS = (900, 1800, 3600, 7200)  # 15, 30, 60, 120 minutes (s)
HORIZON = 3600  # forecast the next 60 minutes
DAY = 43200.0  # one simulated day (s)
BLOCK = 7200  # 2-hour clock blocks
N_BLOCKS = 6
SAMPLE_TIMES = tuple(range(1800, 39601, 300))  # 127 samples per day
N_FEATURES = 4 * 18 + 2 + N_BLOCKS  # 80


def features(dm: DemandMap, released: Sequence[Incident], t: float) -> list[float]:
    """@brief The 80 input values at time t.
    @param dm Public district / vehicle-type tables.
    @param released Incidents released so far (any incident with timestamp > t is ignored anyway).
    @param t Decision time (s).
    @return The feature vector.
    """
    known = [i for i in released if i.timestamp <= t]  # no-leakage rule 1, enforced here too
    x: list[float] = []
    for w in WINDOWS:
        x += [float(c) for c in demand_counts(dm, known, t - w, t)]
    angle = 2 * math.pi * t / DAY
    x += [math.sin(angle), math.cos(angle)]
    block = min(int(t // BLOCK), N_BLOCKS - 1)
    x += [1.0 if b == block else 0.0 for b in range(N_BLOCKS)]
    return x


def target(dm: DemandMap, day: Sequence[Incident], t: float) -> list[float]:
    """@brief The 18 target values: demand per cell in [t, t + 60 min) on a historical day.
    @param dm Public district / vehicle-type tables.
    @param day All incidents of a TRAINING or VALIDATION day.
    @param t Sample time (s).
    @return The target vector.
    """
    return [float(c) for c in demand_counts(dm, day, t, t + HORIZON)]


def day_samples(dm: DemandMap, day: Sequence[Incident]) -> tuple[list[list[float]], list[list[float]]]:
    """@brief (features, targets) of one whole day, one sample per SAMPLE_TIMES entry.
    @param dm Public tables.
    @param day All incidents of the day.
    @return (X rows, Y rows).
    """
    ordered = sorted(day, key=lambda i: i.timestamp)
    xs, ys = [], []
    for t in SAMPLE_TIMES:
        released = [i for i in ordered if i.timestamp <= t]  # what the planner would have seen
        xs.append(features(dm, released, t))
        ys.append(target(dm, ordered, t))
    return xs, ys

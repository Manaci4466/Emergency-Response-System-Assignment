"""@brief Phase 3 (A2): where incidents come from during a simulation (design decision D6).

The planner may only see an incident once it is RELEASED: release_until(t) returns every incident
with timestamp <= t that was not returned before. Times must be finite, non-negative and
non-decreasing. This is exactly the rule of the provided generator, so replaying a generated CSV and
asking the generator directly give the same incidents at the same simulation times.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from src.data_loader import Incident

GENERATOR_DIR = Path(__file__).resolve().parent.parent / "generator"


class IncidentSource(Protocol):
    """@brief Anything that releases incidents over simulation time."""

    def release_until(self, t: float) -> list[Incident]:
        """@brief Incidents with timestamp <= t that were not released before.
        @param t Simulation time (s); finite, non-negative, non-decreasing.
        @return The newly released incidents, in release order.
        """
        ...


class _ReleaseClock:
    """@brief The generator's time rule, shared by both sources."""

    def __init__(self) -> None:
        """@brief Start the clock at t = 0."""
        self._time = 0.0

    def advance(self, t: float) -> None:
        """@brief Move the clock to t.
        @param t The new time.
        @exception ValueError If t is not finite, negative, or earlier than the previous call.
        """
        if not math.isfinite(t) or t < self._time:
            raise ValueError("simulation time must be finite, nonnegative and nondecreasing")
        self._time = float(t)


class CsvReplay:
    """@brief Replays a list of incidents (e.g. from incidents.csv) with the generator's release rule."""

    def __init__(self, incidents: Sequence[Incident]) -> None:
        """@brief Prepare the replay.
        @param incidents The incidents; sorted by timestamp, keeping file order within one second.
        """
        self._incidents = sorted(incidents, key=lambda i: i.timestamp)  # stable sort
        self._index = 0
        self._clock = _ReleaseClock()

    def release_until(self, t: float) -> list[Incident]:
        """@brief Incidents with timestamp <= t, each returned exactly once.
        @param t Simulation time (s).
        @return The newly released incidents.
        @exception ValueError If t breaks the time rule.
        """
        self._clock.advance(t)
        released = []
        while self._index < len(self._incidents):
            inc = self._incidents[self._index]
            if inc.timestamp > t:  # not known yet: no clairvoyance
                break
            released.append(inc)
            self._index += 1
        return released

    @property
    def last_timestamp(self) -> float:
        """@brief Timestamp of the last incident (0 if there are none).
        @return Seconds.
        """
        return self._incidents[-1].timestamp if self._incidents else 0.0


class GeneratorSource:
    """@brief Releases incidents directly from the provided generator (generator/ is not modified)."""

    def __init__(self, seed: int = 42, split: str = "training", day: int = 0,
                 demand_scale: float = 1.0) -> None:
        """@brief Create one generator for one day.
        @param seed Generator seed.
        @param split "training", "validation" or "evaluation".
        @param day Zero-based day index within the split.
        @param demand_scale Demand multiplier (default 1.0).
        """
        # incident_generator imports demand_process by absolute name, so generator/ must be on
        # sys.path; we add it here instead of editing the provided files.
        if str(GENERATOR_DIR) not in sys.path:
            sys.path.insert(0, str(GENERATOR_DIR))
        from incident_generator import IncidentGenerator  # noqa: PLC0415 (needs the path above)
        self._generator = IncidentGenerator(seed=seed, day=day, split=split,
                                            demand_scale=demand_scale)

    def release_until(self, t: float) -> list[Incident]:
        """@brief The generator's newly released incidents, converted to Incident objects.
        @param t Simulation time (s).
        @return The newly released incidents.
        @exception ValueError If t breaks the time rule (raised by the generator).
        """
        return [_to_incident(row) for row in self._generator.release_until(t)]


def _to_incident(row: dict) -> Incident:
    """@brief Convert one generator row (ints for times) to an Incident (floats, like the CSV loader).
    @param row The generator's dict.
    @return The Incident.
    """
    return Incident(id=row["incident_id"], location=row["location"], priority=row["priority"],
                    deadline=float(row["deadline"]), required_capability=row["required_capability"],
                    timestamp=float(row["timestamp"]), time_required=float(row["time_required"]))

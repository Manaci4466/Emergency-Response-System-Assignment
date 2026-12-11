"""Phase 3 (A2) tests: incident releases follow the generator's rule."""
import math
import sys
from pathlib import Path

import pytest

from src.data_loader import Incident, load_incidents
from src.incident_source import GENERATOR_DIR, CsvReplay, GeneratorSource


def generated_csv(tmp_path: Path) -> Path:
    """Write seed 42, training day 0 with the provided generator (same as data/Quickstart/Scenario1)."""
    if str(GENERATOR_DIR) not in sys.path:
        sys.path.insert(0, str(GENERATOR_DIR))
    from incident_generator import write_scenario
    write_scenario(tmp_path / "day", seed=42, day=0, split="training")
    return tmp_path / "day"


def drain(source, tick: float = 1.0, horizon: float = 43200.0) -> list[tuple[float, Incident]]:
    out, k = [], 0
    while (t := k * tick) <= horizon:
        out += [(t, i) for i in source.release_until(t)]
        k += 1
    return out


def test_csv_replay_and_generator_release_the_same_incidents_at_the_same_times(tmp_path: Path) -> None:
    folder = generated_csv(tmp_path)
    csv = drain(CsvReplay(load_incidents(folder / "incidents.csv")))
    gen = drain(GeneratorSource(seed=42, split="training", day=0))
    assert len(csv) == 420  # CLAUDE.md known value
    assert csv == gen
    assert all(t == math.ceil(i.timestamp) for t, i in csv)  # released in the second of its timestamp


def test_release_rule() -> None:
    incs = [Incident("I1", "N1", "Low", 100.0, "x", 5.0, 1.0),
            Incident("I2", "N1", "Low", 100.0, "x", 5.0, 1.0),
            Incident("I3", "N1", "Low", 100.0, "x", 9.0, 1.0)]
    src = CsvReplay(incs)
    assert src.release_until(4) == []
    assert [i.id for i in src.release_until(5)] == ["I1", "I2"]  # timestamp <= t, file order
    assert src.release_until(5) == []  # each incident only once
    assert [i.id for i in src.release_until(100)] == ["I3"]
    for bad in (99, math.nan, math.inf):  # decreasing / not finite
        with pytest.raises(ValueError):
            src.release_until(bad)
    with pytest.raises(ValueError):
        CsvReplay(incs).release_until(-1)  # negative

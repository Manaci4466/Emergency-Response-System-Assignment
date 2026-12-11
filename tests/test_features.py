"""Phase 5 (A2) tests: features use only released incidents; targets are next-hour counts."""
import math
import random

from src.data_loader import Incident, load_city
from src.districts import demand_map
from src.features import N_FEATURES, SAMPLE_TIMES, day_samples, features, target
from src.incident_source import GENERATOR_DIR, GeneratorSource

DM = demand_map(load_city(GENERATOR_DIR / "city"))
DAY = GeneratorSource(42, "training", 0).release_until(43200)


def test_shapes_and_sample_times() -> None:
    assert N_FEATURES == 80 and len(features(DM, DAY, 3600)) == 80
    assert len(target(DM, DAY, 3600)) == 18
    assert SAMPLE_TIMES[0] == 1800 and SAMPLE_TIMES[-1] == 39600 and len(SAMPLE_TIMES) == 127
    xs, ys = day_samples(DM, DAY)
    assert len(xs) == len(ys) == 127


def test_future_incidents_never_change_the_features() -> None:
    rng = random.Random(5)
    nodes = sorted(DM.district_of)
    for t in (1800, 7300, 20000, 39600):
        before = features(DM, [i for i in DAY if i.timestamp <= t], t)
        future = [Incident(f"X{k}", rng.choice(nodes), "Critical", t + 900, "Rescue;Security",
                           t + rng.uniform(0.001, 5000), 600.0) for k in range(50)]
        assert features(DM, DAY, t) == before  # the rest of the real day is ignored
        assert features(DM, DAY + future, t) == before  # so are invented future incidents


def test_windows_clock_and_target_by_hand() -> None:
    inc = lambda iid, ts: Incident(iid, "H1", "Low", ts + 999, "Medical emergency", ts, 1.0)
    amb0 = DM.cell(0, "Ambulance")
    day = [inc("I1", 100.0), inc("I2", 3000.0), inc("I3", 3500.0), inc("I4", 3600.0), inc("I5", 7100.0)]
    x = features(DM, day, 3600.0)
    # windows [t-15m, t), [t-30m, t), [t-60m, t), [t-120m, t); I4 at exactly t is not counted yet
    assert [x[k * 18 + amb0] for k in range(4)] == [2.0, 2.0, 3.0, 3.0]  # I2+I3, I2+I3, +I1, +I1
    assert x[72:74] == [math.sin(2 * math.pi * 3600 / 43200), math.cos(2 * math.pi * 3600 / 43200)]
    assert x[74:] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # clock block 0-2 h
    assert target(DM, day, 3600.0)[amb0] == 2.0  # I4 (at t) and I5 in [t, t+60m)

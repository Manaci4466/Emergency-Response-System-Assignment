"""Phase 5 (A2) tests: one interface, frozen model file, no leakage in the saved configuration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_city
from src.districts import demand_counts, demand_map
from src.features import features
from src.forecasters import MODEL, NAMES, make_forecaster
from src.incident_source import GENERATOR_DIR, GeneratorSource
from src.train_forecaster import fit_scaler

DM = demand_map(load_city(GENERATOR_DIR / "city"))
DAY = GeneratorSource(42, "training", 0).release_until(43200)


@pytest.mark.parametrize("name", NAMES)
def test_interface_and_read_only(name: str) -> None:
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    f = make_forecaster(name, DM)
    released = [i for i in DAY if i.timestamp <= 10000]
    out = f.predict(released, 10000)
    assert len(out) == 18 and all(np.isfinite(out))
    assert f.predict(DAY, 10000) == out  # future incidents are ignored
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == digest  # the frozen file is unchanged


def test_persistence_is_the_last_hour() -> None:
    p = make_forecaster("persistence", DM).predict(DAY, 10000)
    assert p == [float(c) for c in demand_counts(DM, DAY, 6400, 10000)]
    assert p == features(DM, DAY, 10000)[36:54]  # the [t-60m, t) block of the features


def test_saved_model_configuration() -> None:
    data = json.loads(MODEL.read_text())
    assert data["hidden"] in (16, 32, 64) and data["learning_rate"] in (0.01, 0.003)
    assert len(data["training_days"]) == 96 and len(data["validation_days"]) == 24
    assert not set(data["training_days"]) & set(data["validation_days"])  # whole days, disjoint
    best = min(data["grid"], key=lambda g: g["best_val_loss"])  # chosen on validation loss
    assert (best["hidden"], best["learning_rate"], best["best_epoch"]) == \
        (data["hidden"], data["learning_rate"], data["best_epoch"])
    assert len(data["scaler"]["mean"]) == 80 and len(data["weights"]) == 2


def test_scaler_uses_only_the_given_rows() -> None:
    x = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, std = fit_scaler(x)
    assert mean.tolist() == [2.0, 5.0] and std.tolist() == [1.0, 1.0]  # constant feature: std 1


def test_saved_scaler_matches_the_training_days() -> None:
    """The scaler in the file is the mean / std of the TRAINING samples (needs data/Scenarios)."""
    from src.train_forecaster import DATA, dataset
    if not (DATA / "splits.csv").exists():
        pytest.skip("data/Scenarios not generated")
    data = json.loads(MODEL.read_text())
    x, _ = dataset(data["training_days"][:96])
    mean, std = fit_scaler(x)
    assert np.allclose(mean, data["scaler"]["mean"]) and np.allclose(std, data["scaler"]["std"])


def test_standardise_uses_training_rows_only() -> None:
    from src.train_forecaster import standardise
    x_train, x_val = np.array([[0.0], [2.0]]), np.array([[100.0], [300.0]])
    mean, std, xs, xv = standardise(x_train, x_val)
    assert mean.tolist() == [1.0] and std.tolist() == [1.0]  # validation rows play no part
    assert xs.ravel().tolist() == [-1.0, 1.0] and xv.ravel().tolist() == [99.0, 299.0]

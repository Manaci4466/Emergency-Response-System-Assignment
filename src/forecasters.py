"""@brief Phase 5 (A2): four demand forecasters behind ONE interface (D10).

predict(released, t) -> 18 values = expected demand per (district, vehicle type) in [t, t + 60 min),
from released incidents only. All read models/forecaster.json READ-ONLY (it is frozen).
  - tod:         mean target per clock time over the training days (ignores today's calls).
  - persistence: the counts of the last 60 minutes ("the next hour looks like the last hour").
  - linear:      the same trainer without a hidden layer.
  - mlp:         80 -> H ReLU -> 18, the chosen network.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from src.data_loader import Incident
from src.districts import DemandMap, demand_counts
from src.features import SAMPLE_TIMES, features
from src.mlp import MLP

MODEL = Path(__file__).resolve().parent.parent / "models" / "forecaster.json"
NAMES = ("tod", "persistence", "linear", "mlp")


class Forecaster(Protocol):
    """@brief Anything that forecasts next-hour demand from released incidents."""

    def predict(self, released: Sequence[Incident], t: float) -> list[float]:
        """@brief Forecast of the demand per cell in [t, t + 60 min).
        @param released Incidents released so far.
        @param t Decision time (s).
        @return 18 values.
        """
        ...


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    """@brief Read the frozen model file once (never written here)."""
    return json.loads(Path(path).read_text())


class TodForecaster:
    """@brief Mean target per clock time over training days (nearest earlier sample time)."""

    def __init__(self, path: Path = MODEL) -> None:
        """@brief Load the tod table."""
        self.table = {int(t): v for t, v in _load(str(path))["tod"].items()}

    def predict(self, released: Sequence[Incident], t: float) -> list[float]:
        """@brief The training-day mean at the last sample time <= t (clamped to the sample range)."""
        key = max([s for s in SAMPLE_TIMES if s <= t] or [SAMPLE_TIMES[0]])
        return list(self.table[key])


class PersistenceForecaster:
    """@brief The demand of the last 60 minutes."""

    def __init__(self, dm: DemandMap) -> None:
        """@brief Keep the public tables."""
        self.dm = dm

    def predict(self, released: Sequence[Incident], t: float) -> list[float]:
        """@brief Counts per cell in [t - 60 min, t), released incidents only."""
        return [float(c) for c in demand_counts(self.dm, [i for i in released if i.timestamp <= t],
                                                t - 3600, t)]


class NetworkForecaster:
    """@brief The linear model or the MLP from the frozen file (standardised with its saved scaler)."""

    def __init__(self, dm: DemandMap, kind: str = "mlp", path: Path = MODEL) -> None:
        """@brief Load the weights and the training scaler.
        @param dm Public tables.
        @param kind "mlp" or "linear".
        @param path The frozen model file.
        """
        data = _load(str(path))
        self.dm = dm
        self.mean = np.array(data["scaler"]["mean"])
        self.std = np.array(data["scaler"]["std"])
        self.net = MLP.from_json(data["weights"] if kind == "mlp" else data["linear"]["weights"])

    def predict(self, released: Sequence[Incident], t: float) -> list[float]:
        """@brief Network output for the standardised features at t."""
        x = (np.array(features(self.dm, released, t)) - self.mean) / self.std
        return self.net.predict(x[None, :])[0].tolist()


def make_forecaster(name: str, dm: DemandMap, path: Path = MODEL) -> Forecaster:
    """@brief Forecaster by name.
    @param name One of NAMES.
    @param dm Public tables.
    @param path The frozen model file.
    @return The forecaster.
    @exception ValueError For an unknown name.
    """
    if name == "tod":
        return TodForecaster(path)
    if name == "persistence":
        return PersistenceForecaster(dm)
    if name in ("linear", "mlp"):
        return NetworkForecaster(dm, name, path)
    raise ValueError(f"unknown forecaster {name!r}, choose from {NAMES}")

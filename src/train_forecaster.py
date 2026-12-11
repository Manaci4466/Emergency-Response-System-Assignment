"""@brief Phase 5 (A2): train the demand forecaster (ML1: train / validation split, DL1: MLP).

python -m src.train_forecaster  -> models/forecaster.json, results/forecast_training.csv

Data: data/Scenarios (seed 42), split by splits.csv into 96 TRAINING and 24 VALIDATION days; whole
days stay together (no-leakage rule 4). data/Evaluation is never read here.
  - The standardisation (mean, std per feature) is fitted on TRAINING samples only (rule 3).
  - Weights are fitted on training samples; early stopping and the grid H x learning rate are decided
    on the VALIDATION loss only.
  - The tod baseline table (mean target per clock time) also uses training days only.
The saved file holds everything needed to predict without retraining (it is the frozen model).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.data_loader import load_city, load_incidents
from src.districts import demand_map
from src.features import HORIZON, N_FEATURES, SAMPLE_TIMES, WINDOWS, day_samples
from src.incident_source import GENERATOR_DIR
from src.mlp import MLP, TrainResult, train

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Scenarios"
MODEL = ROOT / "models" / "forecaster.json"
TRAINING_CSV = ROOT / "results" / "forecast_training.csv"
SEED = 2026
GRID_H = (16, 32, 64)
GRID_LR = (0.01, 0.003)


def split_days(data: Path = DATA) -> dict[str, list[str]]:
    """@brief Scenario folder names per split, from splits.csv (file order).
    @param data The data/Scenarios folder.
    @return {"training": [...], "validation": [...]}.
    """
    days: dict[str, list[str]] = {"training": [], "validation": []}
    with (data / "splits.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] in days:
                days[row["split"]].append(row["scenario"])
    return days


def dataset(names: list[str], data: Path = DATA) -> tuple[np.ndarray, np.ndarray]:
    """@brief (X, Y) of whole days.
    @param names Scenario folder names.
    @param data The data folder.
    @return X (samples, 80), Y (samples, 18).
    """
    dm = demand_map(load_city(GENERATOR_DIR / "city"))  # public data only
    xs, ys = [], []
    for name in names:
        x, y = day_samples(dm, load_incidents(data / name / "incidents.csv"))
        xs += x
        ys += y
    return np.array(xs), np.array(ys)


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """@brief Mean and standard deviation per feature (std 0 -> 1, so constant features stay 0).
    @param x TRAINING inputs only.
    @return (mean, std).
    """
    std = x.std(axis=0)
    return x.mean(axis=0), np.where(std > 0, std, 1.0)


def standardise(x_train: np.ndarray, x_val: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """@brief Standardise both sets with the scaler of the TRAINING samples only (no-leakage rule 3).
    @param x_train Training inputs.
    @param x_val Validation inputs.
    @return (mean, std, standardised training inputs, standardised validation inputs).
    """
    mean, std = fit_scaler(x_train)  # TRAINING samples only
    return mean, std, (x_train - mean) / std, (x_val - mean) / std


def tod_table(names: list[str], data: Path = DATA) -> dict[str, list[float]]:
    """@brief tod baseline: mean target per sample time over the given (training) days.
    @param names Training day names.
    @param data The data folder.
    @return {str(t): 18 means}.
    """
    _, y = dataset(names, data)
    per_day = y.reshape(len(names), len(SAMPLE_TIMES), -1)
    return {str(t): per_day[:, k, :].mean(axis=0).tolist() for k, t in enumerate(SAMPLE_TIMES)}


def run_grid(xs, ys, xv, yv, hidden_sizes, rates) -> list[tuple[int, float, TrainResult]]:
    """@brief Train every (H, learning rate) of the grid with early stopping.
    @return (H, learning rate, TrainResult) per setting.
    """
    results = []
    for h in hidden_sizes:
        for lr in rates:
            res = train(MLP.create(xs.shape[1], h, ys.shape[1], SEED), xs, ys, xv, yv, lr, SEED)
            print(f"  H = {h:>2}, learning rate {lr}: best epoch {res.best_epoch} of "
                  f"{len(res.history)}, validation loss {res.best_val_loss:.4f}")
            results.append((h, lr, res))
    return results


def main() -> None:
    """@brief Build the datasets, run the grid, save the chosen model and its loss curve."""
    days = split_days()
    print(f"{len(days['training'])} training days, {len(days['validation'])} validation days")
    x_train, y_train = dataset(days["training"])
    x_val, y_val = dataset(days["validation"])
    mean, std, xs, xv = standardise(x_train, x_val)
    print(f"samples: training {len(xs)}, validation {len(xv)}; features {xs.shape[1]}")

    print("MLP grid (chosen on validation loss):")
    grid = run_grid(xs, y_train, xv, y_val, GRID_H, GRID_LR)
    h, lr, best = min(grid, key=lambda g: g[2].best_val_loss)
    print("Linear model (no hidden layer, same trainer):")
    lin_h, lin_lr, lin = min(run_grid(xs, y_train, xv, y_val, (0,), GRID_LR),
                             key=lambda g: g[2].best_val_loss)
    print(f"chosen: H = {h}, learning rate {lr}, best epoch {best.best_epoch}, "
          f"validation loss {best.best_val_loss:.4f}")

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_text(json.dumps({
        "model": "mlp", "hidden": h, "learning_rate": lr, "seed": SEED, "batch": 64,
        "patience": 20, "best_epoch": best.best_epoch, "best_val_loss": best.best_val_loss,
        "grid": [{"hidden": g[0], "learning_rate": g[1], "best_epoch": g[2].best_epoch,
                  "epochs_run": len(g[2].history), "best_val_loss": g[2].best_val_loss} for g in grid],
        "feature_config": {"windows_s": list(WINDOWS), "horizon_s": HORIZON, "n_features": N_FEATURES,
                           "sample_times": [SAMPLE_TIMES[0], SAMPLE_TIMES[-1], 300]},
        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
        "weights": best.model.to_json(),
        "linear": {"learning_rate": lin_lr, "best_epoch": lin.best_epoch,
                   "best_val_loss": lin.best_val_loss, "weights": lin.model.to_json()},
        "tod": tod_table(days["training"]),
        "training_days": days["training"], "validation_days": days["validation"],
    }))
    TRAINING_CSV.parent.mkdir(parents=True, exist_ok=True)
    with TRAINING_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "validation_loss"])
        w.writerows((e, f"{tr:.6f}", f"{va:.6f}") for e, tr, va in best.history)
    print(f"wrote {MODEL.relative_to(ROOT)} and {TRAINING_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

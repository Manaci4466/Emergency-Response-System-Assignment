"""@brief Phase 5: forecast quality of the four forecasters on the VALIDATION days.

Usage: python tools/forecast_eval.py  -> results/forecast_eval.md (table only).
  - MSE: mean over samples and the 18 outputs of (forecast - target)^2.
  - Hottest-district hit rate per vehicle type: over the samples where that type has demand in the
    next hour, the fraction in which the forecast's top district (ties: lowest number) is one of the
    districts with the highest actual demand.
Samples: every 300 s for t in [1800, 39600]; each forecaster sees only incidents with timestamp <= t.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_city, load_incidents  # noqa: E402
from src.districts import N_DISTRICTS, demand_map  # noqa: E402
from src.features import SAMPLE_TIMES, target  # noqa: E402
from src.forecasters import NAMES, make_forecaster  # noqa: E402
from src.incident_source import GENERATOR_DIR  # noqa: E402
from src.train_forecaster import DATA, split_days  # noqa: E402

OUT = ROOT / "results" / "forecast_eval.md"


def evaluate(split: str = "validation") -> list[str]:
    """@brief MSE and hit rates per forecaster on the days of one split.
    @param split "validation" (Phase 5) or another split name in splits.csv.
    @return The Markdown lines.
    """
    dm = demand_map(load_city(GENERATOR_DIR / "city"))
    names = split_days()[split]
    days = [sorted(load_incidents(DATA / n / "incidents.csv"), key=lambda i: i.timestamp) for n in names]
    n_types = len(dm.vehicle_types)
    rows = []
    for fname in NAMES:
        f = make_forecaster(fname, dm)
        se, count = 0.0, 0
        hits, total = [0] * n_types, [0] * n_types
        for day in days:
            for t in SAMPLE_TIMES:
                released = [i for i in day if i.timestamp <= t]
                pred, true = f.predict(released, t), target(dm, day, t)
                se += sum((p - y) ** 2 for p, y in zip(pred, true))
                count += len(true)
                for v in range(n_types):
                    actual = [true[d * n_types + v] for d in range(N_DISTRICTS)]
                    if max(actual) == 0:
                        continue
                    guess = [pred[d * n_types + v] for d in range(N_DISTRICTS)]
                    top = guess.index(max(guess))
                    total[v] += 1
                    hits[v] += actual[top] == max(actual)
        rates = [h / n if n else 0.0 for h, n in zip(hits, total)]
        rows.append([fname, f"{se / count:.4f}", *(f"{100 * r:.1f}%" for r in rates),
                     f"{100 * sum(rates) / n_types:.1f}%"])
    header = ["Forecaster", "MSE", *(f"Hit rate {vt}" for vt in dm.vehicle_types), "Hit rate mean"]
    return [f"# Forecast quality on the {len(names)} {split} days "
            f"({len(SAMPLE_TIMES)} samples per day)", "",
            "Written by tools/forecast_eval.py. The validation days were also used to choose H, the "
            "learning rate and the early-stopping epoch.", "",
            "| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows)]


if __name__ == "__main__":
    text = "\n".join(evaluate()) + "\n"
    OUT.write_text(text)
    print(text)

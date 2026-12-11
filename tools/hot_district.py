"""@brief Which district has the most demand per vehicle type, per training day (fact for the report).

Usage: python tools/hot_district.py  -> results/diagnostics/hot_district.md (table only).
Training days of data/Scenarios only; demand as in src/districts.py (whole 12-hour day).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_city, load_incidents  # noqa: E402
from src.districts import N_DISTRICTS, demand_counts, demand_map  # noqa: E402
from src.incident_source import GENERATOR_DIR  # noqa: E402
from src.train_forecaster import DATA, split_days  # noqa: E402

if __name__ == "__main__":
    dm = demand_map(load_city(GENERATOR_DIR / "city"))
    days = split_days()["training"]
    hot = {vt: Counter() for vt in dm.vehicle_types}
    for name in days:
        counts = demand_counts(dm, load_incidents(DATA / name / "incidents.csv"), 0, 43201)
        for vt in dm.vehicle_types:
            per = [counts[dm.cell(d, vt)] for d in range(N_DISTRICTS)]
            hot[vt][per.index(max(per))] += 1
    lines = [f"# Busiest district per vehicle type over a whole day, {len(days)} training days", "",
             "Written by tools/hot_district.py. Cell = number of days on which that district had the "
             "most demand for that vehicle type (ties: lowest district number).", "",
             "| Vehicle type | " + " | ".join(f"District {d}" for d in range(N_DISTRICTS)) +
             " | Different busiest districts |", "|---|" + "---|" * (N_DISTRICTS + 1)]
    for vt in dm.vehicle_types:
        lines.append(f"| {vt} | " + " | ".join(str(hot[vt][d]) for d in range(N_DISTRICTS)) +
                     f" | {len(hot[vt])} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "diagnostics" / "hot_district.md").write_text(text)
    print(text)

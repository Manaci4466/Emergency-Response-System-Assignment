"""@brief Phase 5/7: write results/forecast_eval.md (validation-day and evaluation-day sections).

Usage: python tools/forecast_eval.py   (same as the forecast part of python -m src.evaluate)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate import write_forecast_eval  # noqa: E402

if __name__ == "__main__":
    print(write_forecast_eval(ROOT / "data" / "Evaluation"))

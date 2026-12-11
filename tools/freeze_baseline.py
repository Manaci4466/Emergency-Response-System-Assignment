"""@brief Phase 4: freeze the baseline (CSP, --reposition none) and write results/baseline.md.

Usage: python tools/freeze_baseline.py
Runs run.py on data/Quickstart/Scenario1 and the three A1 scenarios, writes
results/baseline/<name>/{plan.json, moves.json, statistics.txt} and a table (no conclusions) in
results/baseline.md, with the validator line of every run.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run  # noqa: E402

RUNS = [("Scenario1", ROOT / "data" / "Quickstart" / "Scenario1"),
        ("small", ROOT / "Scenarios" / "small"),
        ("medium", ROOT / "Scenarios" / "medium"),
        ("large", ROOT / "Scenarios" / "large")]
OUT = ROOT / "results" / "baseline"


def grab(pattern: str, text: str, default: str = "-") -> str:
    """@brief First regex group in text, or default."""
    m = re.search(pattern, text)
    return m.group(1) if m else default


def main() -> int:
    """@brief Run the baseline, write the files and the table, print the validator lines.
    @return 1 if any run has validator errors, else 0.
    """
    rows, failed = [], False
    for name, folder in RUNS:
        out = OUT / name
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run.main([str(folder), "--policy", "csp", "--reposition", "none", "--out", str(out)])
        console = buf.getvalue()
        print(console, end="")
        failed |= code != 0
        stats = (out / "statistics.txt").read_text()
        moves = json.loads((out / "moves.json").read_text())
        rows.append([
            name, grab(r"Incidents in scenario: (\d+)", stats), grab(r"\* (\d+) incidents handled", stats),
            grab(r"Deadlines met: ([\d.]+%)", stats), grab(r"Critical on time: (\S+)", stats),
            grab(r"Priority-weighted missed \(late or unhandled\): (\d+)", stats),
            grab(r"Average response time: ([\d.]+ s|n/a)", stats),
            grab(r"1-skill incidents: (\d+ / \d+)", stats), grab(r"2-skill incidents: (\d+ / \d+)", stats),
            grab(r"Unhandled at end of day: (\d+)", stats),
            grab(r"Overtime \(work after shift end\): ([\d.]+ s)", stats),
            grab(r"Team sizes: (.*)", stats), str(len(moves)),
            grab(r"plan valid: (.*)", console),
        ])
    header = ["Scenario", "Incidents", "Handled", "Deadlines met", "Critical on time",
              "Weighted missed", "Avg response", "1-skill on time", "2-skill on time",
              "Unhandled at end", "Overtime", "Team sizes", "Moves", "Validator"]
    lines = ["# Baseline (policy csp, --reposition none, tau 0.5, tick 1 s)", "",
             "Written by tools/freeze_baseline.py. Files: results/baseline/<scenario>/.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (ROOT / "results" / "baseline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

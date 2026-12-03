"""Show inexpensive, best-effort progress; never certify scientific completion."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "reference_v4": (100, 250_000_000),
    "extension_v4": (600, 18_000_000),
    "optimization_v5_development": (80, 800_000),
    "optimization_v5_confirmation": (160, 3_200_000),
}


def progress(name, expected_runs, expected_rounds):
    directory = ROOT / "runs" / name
    completed = failed = rounds = active = 0
    if directory.exists():
        for run in directory.iterdir():
            if not run.is_dir():
                continue
            summary = run / "summary.json"
            if summary.exists():
                row = json.loads(summary.read_text(encoding="utf-8"))
                if row.get("status") == "completed":
                    completed += 1
                    rounds += row["completed_rounds"]
                    continue
                failed += row.get("status") == "failed"
            metrics = run / "metrics.csv"
            if metrics.exists():
                latest = 0
                with metrics.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        try:
                            latest = max(latest, int(row.get("round", "0")))
                        except (TypeError, ValueError):
                            pass  # A concurrently appended last line may be incomplete.
                rounds += latest
                active += latest > 0
    return {
        "study": name,
        "completed_runs": completed,
        "planned_runs": expected_runs,
        "runs_with_partial_metrics": active,
        "failed_summaries": failed,
        "observed_rounds_lower_bound": rounds,
        "planned_rounds": expected_rounds,
        "publication_status": "requires independent validation",
    }


if __name__ == "__main__":
    print(json.dumps([progress(name, *counts) for name, counts in STUDIES.items()], indent=2))

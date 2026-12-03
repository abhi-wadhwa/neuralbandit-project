"""Compare a fresh follow-up analysis with published scientific result tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

from reproduce_submission import compare_tables

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "reference": ("reference_v4_analysis", 100),
    "extension": ("extension_v4_analysis", 600),
    "committee-development": ("optimization_v5_development_analysis", 80),
    "committee-confirmation": ("optimization_v5_confirmation_analysis", 160),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, run_count):
    left, right = read(actual), read(expected)
    if len(left) != run_count or len(right) != run_count:
        raise ValueError("Both tables must contain the complete declared cohort")
    if set(left[0]) != set(right[0]):
        raise ValueError("Analysis schemas differ")
    keys = ["environment", "method", "seed"]
    left_keys = {tuple(row[k] for k in keys) for row in left}
    right_keys = {tuple(row[k] for k in keys) for row in right}
    if len(left_keys) != run_count or left_keys != right_keys:
        raise ValueError("Missing, duplicated or changed method/task/seed identities")
    excluded = sorted(
        name
        for name in left[0]
        if name.startswith(("elapsed_seconds", "rounds_per_second", "peak_rss_bytes"))
    )
    fields = [name for name in left[0] if name not in excluded]
    identities = {
        "environment",
        "method",
        "seed",
        "run_id",
        "config_hash",
        "horizon",
        "metric_kind",
        "committee_members",
        "trainable_reward_parameters",
    }
    paired = zip(
        sorted(left, key=lambda row: tuple(row[k] for k in keys)),
        sorted(right, key=lambda row: tuple(row[k] for k in keys)),
        strict=True,
    )
    for actual_row, expected_row in paired:
        for field in fields:
            if field in identities:
                if actual_row[field] != expected_row[field]:
                    raise ValueError(f"Scientific identity/count changed: {field}")
                continue
            # Identical strings such as 'nan' must not bypass finite-value checks.
            for value in (actual_row[field], expected_row[field]):
                if value == "":  # Optional neural-only diagnostics are blank for LinUCB.
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    raise ValueError(f"Nonfinite scientific field: {field}")
    with tempfile.TemporaryDirectory(prefix="bandit_table_comparison_") as temp:
        paths = []
        for name, rows in [("actual", left), ("published", right)]:
            path = Path(temp) / (name + ".csv")
            paths.append(path)
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda row: tuple(row[k] for k in keys)))
        report = compare_tables(*paths, tolerance=1e-8)
    return dict(**report, excluded_columns=excluded, compared_columns=fields)


def check_selection(actual, expected):
    left, right = (json.loads(path.read_text()) for path in (actual, expected))
    fields = ["eligible", "selected_candidate", "best_candidate_even_if_ineligible"]
    for field in fields:
        if left[field] != right[field]:
            raise ValueError(f"Development selection changed: {field}")
    return {field: left[field] for field in fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new comparison receipt")
    folder, count = STUDIES[args.study]
    expected = ROOT / "artifacts" / folder / "per_seed.csv"
    actual = args.analysis / "per_seed.csv"
    report = {
        "status": "scientific_per_seed_tables_match",
        "study": args.study,
        "comparison": check(actual, expected, count),
        "published_table_sha256": digest(expected),
        "actual_table_sha256": digest(actual),
        "script_sha256": digest(Path(__file__)),
        "scope": (
            "Checks all per-seed scientific columns after the study's own analyzer. "
            "Timing and RSS are excluded. This does not recreate the historical execution "
            "provenance, compare every round, or validate a new scientific hypothesis."
        ),
    }
    if args.study == "committee-development":
        actual_selection = args.analysis / "selection.json"
        published_selection = ROOT / "artifacts" / folder / "selection.json"
        report["selection_agreement"] = check_selection(actual_selection, published_selection)
        report["actual_selection_sha256"] = digest(actual_selection)
        report["published_selection_sha256"] = digest(published_selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Independently recompute compact published tables, without project analysis helpers.

Checks archived per-seed tables, not raw checkpoints or new scientific executions.
Requires NumPy from the locked environment. Refuses incomplete matrix sizes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(actual, expected):
    if not math.isfinite(actual) or not math.isclose(actual, float(expected), abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f"Published value disagrees: {actual} versus {expected}")


def sign_probability(differences):
    wins = int(np.sum(differences > 0))
    losses = int(np.sum(differences < 0))
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)


def audit(folder, count, group_count, replicates, reference=False, clustered=False):
    directory = ROOT / "artifacts" / folder
    inputs = {}

    def read(name):
        path = directory / name
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    rows = read("per_seed.csv")
    keys = {(r["environment"], r["method"], r["seed"]) for r in rows}
    if len(rows) != count or len(keys) != count:
        raise ValueError("Wrong or duplicated per-seed matrix")
    groups = defaultdict(list)
    for row in rows:
        groups[row["environment"], row["method"]].append(row)
    if len(groups) != group_count or any(len(v) != replicates for v in groups.values()):
        raise ValueError("Incomplete task/method groups")

    def values(environment, method, field):
        grouped = defaultdict(list)
        for row in rows:
            if row["method"] == method and (environment == "aggregate" or row["environment"] == environment):
                grouped[int(row["seed"])].append(float(row[field]))
        expected_tasks = 4 if environment == "aggregate" else 1
        if len(grouped) != replicates or any(len(v) != expected_tasks for v in grouped.values()):
            raise ValueError("Incomplete seed cluster")
        return {s: np.mean(grouped[s]) for s in sorted(grouped)}

    means = read("method_means.csv")
    for row in means:
        fields = ("cumulative_mistakes", "mean_accuracy", "last_100k_accuracy") if reference else ("regret", "reward")
        for field in fields:
            sample = np.array(list(values(row["environment"], row["method"], field).values()))
            check(sample.mean(), row[field + "_mean"])
            check(sample.std(ddof=1), row[field + ("_seed_sd" if clustered else "_sd")])
    comparisons = [] if reference else read("paired_comparisons.csv")
    expected_comparisons = 15 if clustered else 24
    if not reference and len(comparisons) != expected_comparisons:
        raise ValueError("Incomplete contrast family")
    ps = []
    secondary = []
    for row in comparisons:
        a = values(row["environment"], row["control"], "regret")
        b = values(row["environment"], row["candidate"], "regret")
        if a.keys() != b.keys():
            raise ValueError("Mismatched paired seeds")
        d = np.array([a[s] - b[s] for s in a])
        check(len(d), row["n_pairs"])
        check(d.mean(), row["mean_benefit"])
        # One independent vectorized whole-seed bootstrap per contrast.
        indices = np.random.default_rng(1729).integers(len(d), size=(10000, len(d)))
        low, high = np.quantile(d[indices].mean(axis=1), [.025, .975])
        check(low, row["ci_low"])
        check(high, row["ci_high"])
        for name, outcome in (("wins", d > 0), ("ties", d == 0), ("losses", d < 0)):
            check(outcome.sum(), row[name])
        p = sign_probability(d)
        check(p, row["sign_p" if clustered else "exact_sign_p"])
        factor = 1 if clustered else 100
        check(factor * d.mean() / np.mean(list(a.values())), row["relative_benefit" if clustered else "percent_benefit"])
        if row["primary"] == "False":
            ps.append(p)
            secondary.append(row)
    if secondary:
        running = 0
        for rank, index in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
            running = max(running, min(1.0, (len(ps) - rank) * ps[index]))
            check(running, secondary[index]["holm_p" if clustered else "holm_secondary_p"])
    return {"per_seed_rows": len(rows), "mean_groups": len(means), "contrasts": len(comparisons), "secondary_tests": len(secondary), "input_sha256": inputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "status": "passed",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "scope": "Archived compact per-seed tables and frozen figure/table hashes; not a raw-checkpoint audit or fresh experiment",
        "script_sha256": sha(Path(__file__)),
        "studies": {
            "V4": audit("extension_v4_analysis", 600, 30, 20),
            "V5_confirmation": audit("optimization_v5_confirmation_analysis", 160, 16, 10, clustered=True),
            "reference": audit("reference_v4_analysis", 100, 10, 10, reference=True),
        },
    }
    previous = json.loads((ROOT / "artifacts/submission_visual_qa.json").read_text())
    hashes = {
        k: v for k, v in previous["source_inputs_sha256"].items()
        if "/generated/" in k or "/figures/" in k
    }
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Archived publication asset changed: {relative}")
    result["unchanged_publication_assets"] = hashes
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Passed: 860 per-seed rows, 39 contrasts, 37 Holm corrections, and publication asset hashes")


if __name__ == "__main__":
    main()

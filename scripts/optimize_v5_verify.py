"""Independently verify the completed V5 confirmation without its analysis helpers."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root, output):
    if output.exists():
        raise FileExistsError("Choose a new verification output")
    analysis = root / "artifacts/optimization_v5_confirmation_analysis"
    plan = json.loads((root / "artifacts/optimization_v5_confirmation_plan.json").read_text())
    rows = csv_read(analysis / "per_seed.csv")
    comparisons = csv_read(analysis / "paired_comparisons.csv")
    assert len(rows) == 160 and len(comparisons) == 15
    expected_runs = {item["run_id"]: item for item in plan["records"]}
    assert {row["run_id"] for row in rows} == set(expected_runs)
    assert len({(row["method"], row["environment"], row["seed"]) for row in rows}) == 160
    maximum = 0.0
    for row in rows:
        summary = json.loads(
            (
                root / "runs/optimization_v5_confirmation" / row["run_id"] / "summary.json"
            ).read_text()
        )
        assert summary["completed_rounds"] == 20000
        assert summary["code_hash"] == plan["code_hash"]
        assert summary["config_hash"] == expected_runs[row["run_id"]]["config_hash"]
        discrepancy = abs(float(row["regret"]) - summary["cumulative_regret"])
        assert discrepancy < 1e-6
        maximum = max(maximum, discrepancy)
        cfg = summary["config"]
        if row["method"] != "linucb":
            bank = cfg["agent"]["committee"]
            parameters = (
                cfg["environment"]["num_actions"]
                * (cfg["environment"]["context_dim"] + 1)
                * sum(bank["hidden_sizes"])
                * len(bank["learning_rates"])
            )
            assert int(row["trainable_reward_parameters"]) == parameters
    raw_p = []
    secondary_rows = []
    for comparison in comparisons:
        grouped = defaultdict(list)
        for row in rows:
            if (
                comparison["environment"] == "aggregate"
                or row["environment"] == comparison["environment"]
            ):
                grouped[row["method"], int(row["seed"])].append(float(row["regret"]))
        seeds = list(range(9100, 9110))
        difference = np.array(
            [
                np.mean(grouped[comparison["control"], seed])
                - np.mean(grouped[comparison["candidate"], seed])
                for seed in seeds
            ]
        )
        rng = np.random.default_rng(1729)
        sampled = difference[rng.integers(0, 10, size=(10000, 10))].mean(axis=1)
        low, high = np.quantile(sampled, [0.025, 0.975])
        for key, expected in [
            ("mean_benefit", difference.mean()),
            ("ci_low", low),
            ("ci_high", high),
        ]:
            discrepancy = abs(float(comparison[key]) - expected)
            assert discrepancy < 1e-8, (key, discrepancy)
            maximum = max(maximum, discrepancy)
        wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
        n = wins + losses
        p = (
            min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
            if n
            else 1.0
        )
        assert float(comparison["sign_p"]) == p
        assert int(comparison["wins"]) == wins and int(comparison["losses"]) == losses
        if comparison["primary"] != "True":
            secondary_rows.append(comparison)
            raw_p.append(p)
    assert len(raw_p) == 14
    order = sorted(range(14), key=lambda index: raw_p[index])
    previous = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, max(previous, (14 - rank) * raw_p[index]))
        assert abs(float(secondary_rows[index]["holm_p"]) - adjusted) < 1e-15
        previous = adjusted
    record = dict(
        status="passed",
        independent_of_project_inference_helpers=True,
        confirmation_runs=160,
        comparisons_verified=15,
        secondary_holm_tests=14,
        maximum_absolute_numeric_discrepancy=float(maximum),
        plan_sha256=sha(root / "artifacts/optimization_v5_confirmation_plan.json"),
        per_seed_sha256=sha(analysis / "per_seed.csv"),
        comparisons_sha256=sha(analysis / "paired_comparisons.csv"),
        verification_script_sha256=sha(Path(__file__)),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root.resolve(), args.output.resolve())

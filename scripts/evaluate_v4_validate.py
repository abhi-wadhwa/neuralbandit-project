"""Independently check V4 publication statistics against raw run summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(run_root, analysis_root, output, check_inputs=True):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((ROOT / "artifacts/extension_v4_plan.json").read_text())
    expected = {r["run_id"]: r for r in plan["records"]}
    summaries = [json.loads(p.read_text()) for p in run_root.rglob("summary.json")]
    if len(summaries) != 600 or {s["run_id"] for s in summaries} != set(expected):
        raise ValueError("Raw run coverage differs from fixed matrix")
    by_key = {}
    for row in summaries:
        key = (row["environment"], row["algorithm"], row["seed"])
        if key in by_key or row["status"] != "completed":
            raise ValueError("Duplicate or incomplete run")
        target = expected[row["run_id"]]
        if (
            row["completed_rounds"] != target["horizon"]
            or row["config_hash"] != target["config_hash"]
            or row["code_hash"] != plan["code_hash"]
        ):
            raise ValueError("Raw run identity differs")
        by_key[key] = row
    per_seed = read_csv(analysis_root / "per_seed.csv")
    if {(r["environment"], r["method"], int(r["seed"])) for r in per_seed} != set(by_key):
        raise ValueError("Per-seed table does not cover every raw run")
    differences = []
    for row in per_seed:
        raw = by_key[row["environment"], row["method"], int(row["seed"])]
        differences.extend(
            [
                abs(float(row["regret"]) - raw["cumulative_regret"]),
                abs(float(row["reward"]) - raw["cumulative_reward"]),
            ]
        )
    if len(per_seed) != 600 or max(differences) > 1e-6:
        raise ValueError("Per-seed table disagrees with raw summaries")
    means = read_csv(analysis_root / "method_means.csv")
    groups = {(environment, method) for environment, method, seed in by_key}
    if len(means) != 30 or {(r["environment"], r["method"]) for r in means} != groups:
        raise ValueError("Method means do not cover every task/control")
    for row in means:
        raw_rows = [
            r
            for (environment, method, seed), r in by_key.items()
            if (environment, method) == (row["environment"], row["method"])
        ]
        if len(raw_rows) != 20 or int(row["n"]) != 20:
            raise ValueError("Incorrect averaging unit")
        for reported, source in [
            ("regret", "cumulative_regret"),
            ("reward", "cumulative_reward"),
            ("elapsed_seconds", "elapsed_seconds"),
        ]:
            values = np.array([r[source] for r in raw_rows])
            for suffix, value in [("mean", values.mean()), ("sd", values.std(ddof=1))]:
                observed = float(row[reported + "_" + suffix])
                if not np.isfinite(observed) or abs(observed - value) > 1e-6:
                    raise ValueError("Method mean/SD disagrees with raw summaries")
    pairs = read_csv(analysis_root / "paired_comparisons.csv")
    if len(pairs) != 24 or sum(row["primary"] == "True" for row in pairs) != 1:
        raise ValueError("Wrong inferential family")
    expected_pairs = {
        (environment, method)
        for environment in {key[0] for key in by_key}
        for method in {r["method"] for r in plan["records"]} - {"unweighted_mse"}
    }
    if {(row["environment"], row["control"]) for row in pairs} != expected_pairs:
        raise ValueError("Wrong paired comparison identities")
    discrepancies, secondary, raw_ps = [], [], []
    for row in pairs:
        env, control = row["environment"], row["control"]
        if any(
            not math.isfinite(float(row[k]))
            for k in ["mean_benefit", "ci_low", "ci_high", "exact_sign_p"]
        ):
            raise ValueError("Nonfinite reported statistic")
        if (row["primary"] == "True") != (
            env == plan["primary"]["environment"] and control == plan["primary"]["control"]
        ):
            raise ValueError("Wrong primary comparison")
        seeds = sorted(seed for e, method, seed in by_key if e == env and method == control)
        effects = np.asarray(
            [
                by_key[env, control, seed]["cumulative_regret"]
                - by_key[env, "unweighted_mse", seed]["cumulative_regret"]
                for seed in seeds
            ]
        )
        if len(effects) != 20:
            raise ValueError("Missing seed pair")
        sampled = (
            np.random.default_rng(1729).choice(effects, size=(10000, 20), replace=True).mean(axis=1)
        )
        lower, upper = np.quantile(sampled, [0.025, 0.975])
        for name, observed in [
            ("mean_benefit", effects.mean()),
            ("ci_low", lower),
            ("ci_high", upper),
        ]:
            discrepancies.append(abs(float(row[name]) - observed))
        wins, losses = int(np.count_nonzero(effects > 0)), int(np.count_nonzero(effects < 0))
        if (
            int(row["wins"]) != wins
            or int(row["losses"]) != losses
            or int(row["ties"]) != 20 - wins - losses
        ):
            raise ValueError("Incorrect sign counts")
        n = wins + losses
        p = (
            min(1.0, sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) * 2 / 2**n)
            if n
            else 1.0
        )
        if abs(float(row["exact_sign_p"]) - p) > 1e-15:
            raise ValueError("Incorrect exact sign p")
        if row["primary"] != "True":
            secondary.append(row)
            raw_ps.append(p)
    if max(discrepancies) > 1e-6:
        raise ValueError("Paired bootstrap does not reproduce from raw summaries")
    if len(secondary) != 23:
        raise ValueError("Wrong secondary family size")
    ranked = sorted(range(23), key=lambda i: raw_ps[i])
    bound = 0.0
    for rank, i in enumerate(ranked):
        bound = max(bound, min(1.0, raw_ps[i] * (23 - rank)))
        if abs(float(secondary[i]["holm_secondary_p"]) - bound) > 1e-15:
            raise ValueError("Incorrect Holm adjustment")
    manifest = json.loads((analysis_root / "analysis.json").read_text())
    checked = 0
    if check_inputs:
        for item in manifest["inputs"]:
            path = Path(item["path"])
            if not path.is_absolute():
                path = ROOT / path
            if digest(path) != item["sha256"]:
                raise ValueError(f"Changed analysis input: {path}")
            checked += 1
    result = dict(
        status="passed",
        checked_at_utc=datetime.now(UTC).isoformat(),
        raw_runs=600,
        paired_comparisons=24,
        method_mean_groups=30,
        secondary_tests=23,
        max_per_seed_difference=max(differences),
        max_statistical_difference=float(max(discrepancies)),
        sign_tests_match=True,
        holm_adjustment_matches=True,
        analysis_inputs_verified=checked,
        plan_sha256=digest(ROOT / "artifacts/extension_v4_plan.json"),
        analysis_artifacts={
            p.name: digest(p) for p in sorted(analysis_root.iterdir()) if p.is_file()
        },
        raw_input_hash_binding="analysis.json:inputs, bound by analysis_artifacts SHA-256",
        verifier_sha256=digest(Path(__file__)),
        scope="Independent raw-summary reanalysis; no training and no imported inference helpers",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/extension_v4")
    parser.add_argument("--analysis", type=Path, default=ROOT / "artifacts/extension_v4_analysis")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/extension_v4_validation.json"
    )
    parser.add_argument("--skip-input-hashes", action="store_true")
    args = parser.parse_args()
    validate(args.runs, args.analysis, args.output, not args.skip_input_hashes)

"""Freeze, execute, and analyze the complete original-reference comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from neuralbandit.checkpoint import load_checkpoint, write_json
from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import code_identity, execute_sweep, run_identity

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/reference_v4.yaml"
PLAN = ROOT / "artifacts/reference_v4_plan.json"
OUTPUT = ROOT / "runs/reference_v4"
METHODS = ["nb3", "nb2_original", "linucb", "linear_cts", "banditron"]
SOURCE_ACCURACY = {
    "nb2_original": 0.76,
    "nb3": 0.73,
    "linucb": 0.72,
    "linear_cts": 0.73,
    "banditron": 0.57,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if PLAN.exists() or CONFIG.exists():
        raise FileExistsError("The reference study is already frozen; do not overwrite it")
    config = yaml.safe_load((ROOT / "configs/reference.yaml").read_text())
    config["experiment"] = "reference_v4_full_source_benchmark"
    order = {v["label"]: v for v in config["variants"]}
    config["variants"] = [order[name] for name in METHODS]
    CONFIG.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n")
    resolved = resolve_configs(CONFIG)
    identity = code_identity()
    plan = {
        "declared_at_utc": datetime.now(UTC).isoformat(),
        "status": "frozen_before_reference_outcomes",
        "study": "Original-paper benchmark reproduction attempt, not new candidate selection",
        "code_hash": identity["code_hash"],
        "source_commit": identity["git_revision"],
        "config_sha256": sha(CONFIG),
        "resolved_configs_hash": canonical_hash(resolved),
        "orchestration_script_sha256": sha(__file__),
        "runner_sha256": sha(ROOT / "src/neuralbandit/runner.py"),
        "source_contract_sha256": sha(ROOT / "docs/reproduction_contract.md"),
        "source_pdf_sha256": sha(ROOT / "artifacts/sources/neuralbandit_1409.8191.pdf"),
        "runs": len(resolved),
        "total_rounds": sum(c["horizon"] for c in resolved),
        "seeds": config["seeds"],
        "horizon": config["horizon"],
        "methods": METHODS,
        "environments": [e["label"] for e in config["environments"]],
        "published_stationary_last_100k_accuracy": SOURCE_ACCURACY,
        "metrics": [
            "cumulative perfect-label mistakes",
            "accuracy over final 100000 rounds",
            "paired method differences",
            "source accuracy offset curve (approximate only)",
        ],
        "inference": "Whole-seed paired percentile bootstrap, 10000 draws with seed 2026; descriptive intervals, no confirmatory significance family",
        "reference_metric_caveat": "0.93*t minus observed reward is only a published-accuracy-offset proxy. Original classifier predictions are unavailable; it is not exact historical classifier regret.",
        "horizon_caveat": "2500000 rounds inferred from Figure 1, not explicitly stated in source text",
        "stopping": "Complete all 100 runs, regardless of results; no outcome-based additions or exclusions",
        "expected": [
            dict(
                run_id=run_identity(c, identity["code_hash"]),
                config_hash=canonical_hash(c),
                method=c["agent"]["label"],
                environment=c["environment"]["label"],
                seed=c["seeds"][0],
            )
            for c in resolved
        ],
    }
    write_json(PLAN, plan)
    print(json.dumps({"frozen": str(PLAN), "runs": len(resolved), "rounds": plan["total_rounds"]}))


def checked_plan():
    plan = json.loads(PLAN.read_text())
    if plan["code_hash"] != code_identity()["code_hash"]:
        raise ValueError("Scientific source changed after reference freeze")
    if plan["config_sha256"] != sha(CONFIG):
        raise ValueError("Reference configuration changed after freeze")
    if plan["orchestration_script_sha256"] != sha(__file__):
        raise ValueError("Reference orchestration/analysis changed after freeze")
    configs = resolve_configs(CONFIG)
    if canonical_hash(configs) != plan["resolved_configs_hash"]:
        raise ValueError("Resolved reference matrix changed")
    return plan, configs


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan, _ = checked_plan()
    if output.exists():
        raise FileExistsError("Choose a new analysis output directory")
    observations, curves, evidence = [], [], {}
    for expected in plan["expected"]:
        directory = OUTPUT / expected["run_id"]
        sp = directory / "summary.json"
        summary = json.loads(sp.read_text())
        if summary["status"] != "completed" or summary["completed_rounds"] != plan["horizon"]:
            raise ValueError(f"Incomplete planned run: {directory}")
        if (
            summary["code_hash"] != plan["code_hash"]
            or summary["config_hash"] != expected["config_hash"]
        ):
            raise ValueError("Run identity differs from reference plan")
        cp_path = directory / "checkpoint.pt"
        checkpoint = load_checkpoint(cp_path)
        rewards = checkpoint["rewards"]
        regrets = checkpoint["regrets"]
        if len(rewards) != plan["horizon"] or not np.array_equal(regrets, 1.0 - rewards):
            raise ValueError("Reference outcome arrays violate perfect-label mistake identity")
        if float(regrets.sum()) != summary["cumulative_regret"]:
            raise ValueError("Summary/checkpoint outcome mismatch")
        observations.append(
            {
                **expected,
                "cumulative_mistakes": float(regrets.sum()),
                "mean_accuracy": float(rewards.mean()),
                "last_100k_accuracy": float(rewards[-100000:].mean()),
                "elapsed_seconds": summary["elapsed_seconds"],
                "peak_rss_bytes": summary["peak_rss_bytes"],
            }
        )
        cumulative = np.cumsum(rewards)
        for end in range(10000, len(rewards) + 1, 10000):
            correct = float(cumulative[end - 1])
            curves.append(
                {
                    "method": expected["method"],
                    "environment": expected["environment"],
                    "seed": expected["seed"],
                    "round": end,
                    "cumulative_mistakes": end - correct,
                    "published_accuracy_offset_proxy": 0.93 * end - correct,
                }
            )
        evidence[sp.relative_to(ROOT).as_posix()] = sha(sp)
        evidence[cp_path.relative_to(ROOT).as_posix()] = sha(cp_path)
    output.mkdir(parents=True)
    write_csv(output / "per_seed.csv", observations)
    write_csv(output / "curve_data.csv", curves)
    groups = defaultdict(list)
    for row in observations:
        groups[row["environment"], row["method"]].append(row)
    means = []
    for (env, method), rows in sorted(groups.items()):
        result = {"environment": env, "method": method, "n_seeds": len(rows)}
        for metric in [
            "cumulative_mistakes",
            "mean_accuracy",
            "last_100k_accuracy",
            "elapsed_seconds",
        ]:
            values = [r[metric] for r in rows]
            result[metric + "_mean"] = float(np.mean(values))
            result[metric + "_sd"] = float(np.std(values, ddof=1))
        result["source_last_100k_accuracy"] = (
            SOURCE_ACCURACY[method] if env == "covtype_stationary" else ""
        )
        result["source_difference_percentage_points"] = (
            100 * (result["last_100k_accuracy_mean"] - SOURCE_ACCURACY[method])
            if env == "covtype_stationary"
            else ""
        )
        means.append(result)
    write_csv(output / "method_means.csv", means)
    contrasts = []
    for env in plan["environments"]:
        base = {r["seed"]: r for r in groups[env, "nb2_original"]}
        for method in METHODS:
            if method == "nb2_original":
                continue
            for metric in ["cumulative_mistakes", "last_100k_accuracy"]:
                other = {r["seed"]: r for r in groups[env, method]}
                d = np.array([base[s][metric] - other[s][metric] for s in plan["seeds"]])
                rng = np.random.default_rng(2026)
                sampled = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
                lo, hi = np.percentile(sampled, [2.5, 97.5])
                contrasts.append(
                    {
                        "environment": env,
                        "baseline": "nb2_original",
                        "other": method,
                        "metric": metric,
                        "direction": "NB2 minus other; lower mistakes / higher accuracy is better",
                        "mean_difference": float(d.mean()),
                        "ci_low": float(lo),
                        "ci_high": float(hi),
                        "n_pairs": len(d),
                    }
                )
    write_csv(output / "paired_comparisons.csv", contrasts)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    colors = {
        "nb2_original": "#0072B2",
        "nb3": "#D55E00",
        "linucb": "#009E73",
        "linear_cts": "#CC79A7",
        "banditron": "#999999",
    }
    for ax, env in zip(axes, plan["environments"], strict=True):
        for method in METHODS:
            matrix = np.array(
                [
                    [
                        r["cumulative_mistakes"]
                        for r in curves
                        if r["environment"] == env and r["method"] == method and r["seed"] == seed
                    ]
                    for seed in plan["seeds"]
                ]
            )
            x = np.arange(10000, plan["horizon"] + 1, 10000) / 1e6
            mean, sd = matrix.mean(axis=0) / 1e6, matrix.std(axis=0, ddof=1) / 1e6
            ax.plot(x, mean, label=method, color=colors[method])
            ax.fill_between(x, mean - sd, mean + sd, color=colors[method], alpha=0.12)
        ax.set(
            xlabel="Rounds (millions)",
            ylabel="Cumulative mistakes (millions)",
            title=env.replace("covtype_", "").title(),
        )
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=8)
    figure.savefig(output / "reference_mistake_curves.pdf")
    figure.savefig(output / "reference_mistake_curves.png", dpi=180)
    plt.close(figure)
    write_json(
        output / "integrity.json",
        {
            "status": "all_100_reference_runs_completed_and_checked",
            "plan_sha256": sha(PLAN),
            "source_hash": plan["code_hash"],
            "input_hashes": evidence,
            "analysis_script_sha256": sha(__file__),
            "runs": len(observations),
            "rounds": len(observations) * plan["horizon"],
        },
    )
    lines = [
        "# Original-reference benchmark results",
        "",
        "Complete 100-run / 250-million-round reproduction attempt. Curves show mean and seed SD. Differences from the published outcomes are results, not grounds for changing settings.",
        "",
        "| Environment | Method | Last-100k accuracy | Source stationary accuracy | Difference (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in means:
        lines.append(
            f"| {r['environment']} | {r['method']} | {100 * r['last_100k_accuracy_mean']:.2f}% | {r['source_last_100k_accuracy']} | {r['source_difference_percentage_points']} |"
        )
    lines += [
        "",
        "The source classifier's per-example predictions are unavailable. The separate accuracy-offset proxy in curve_data.csv must not be called exact historical regret. See docs/reproduction_contract.md for all interpretations.",
    ]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"analysis": str(output), "runs": len(observations), "rounds": plan["total_rounds"]}
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "run", "analyze"])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--analysis-output", type=Path, default=ROOT / "artifacts/reference_v4_analysis"
    )
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "run":
        _, configs = checked_plan()
        execute_sweep(configs, OUTPUT, jobs=args.jobs, resume=True)
        analyze(args.analysis_output)
    else:
        analyze(args.analysis_output)


if __name__ == "__main__":
    main()

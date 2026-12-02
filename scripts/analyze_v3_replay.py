"""Verify and descriptively summarize every fixed replay diagnostic cell."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    "brier_excess",
    "expected_log_loss",
    "log_loss_excess",
    "greedy_policy_regret",
    "saturation_fraction",
    "probability_clipping_fraction",
    "step_norm_mean",
    "step_norm_max",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/v3_replay_diagnostics")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/v3_replay_analysis")
    args = parser.parse_args()
    source, output = args.input, args.output
    if output.exists():
        raise FileExistsError("Never overwrite completed analysis")
    manifest = json.loads((source / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert sha(source / "plan.json") == manifest["plan_sha256"]
    assert sha(source / "protocol.json") == manifest["protocol_sha256"]
    for name, digest in manifest["output_hashes"].items():
        assert sha(source / name) == digest
    plan = json.loads((source / "plan.json").read_text())
    protocol = json.loads((source / "protocol.json").read_text())
    assert protocol["script_hash"] == sha(ROOT / "scripts/v3_replay_diagnostics.py")
    for record in plan["logs"] + plan["evaluators"]:
        assert sha(source / record["path"]) == record["file_sha256"]
    runs = json.loads((source / "runs.json").read_text())
    for run in runs:
        assert sha(source / run["checkpoint"]) == run["checkpoint_sha256"]
    rows = read_csv(source / "metrics.csv")
    assert len(rows) == 1160 and len(runs) == 72
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["cell"], row["model"])].append(row)
    assert all(
        len(group) == 4 and {r["seed"] for r in group} == {"5000", "5001", "5002", "5003"}
        for group in grouped.values()
    )
    # Independently recompute primary Brier and greedy regret from saved predictions.
    for run in runs:
        with np.load(source / run["checkpoint"]) as checkpoint:
            prediction = checkpoint["test_predictions"][:, 7]  # fixed width25/.01
        with np.load(source / "data" / f"seed{run['seed']}_evaluator_only.npz") as evaluator:
            means = evaluator["expected_rewards"]
        metrics = next(
            row
            for row in rows
            if row["seed"] == str(run["seed"])
            and row["policy"] == run["policy"]
            and row["cell"] == run["cell"]
            and row["primary_model"] == "True"
        )
        brier = np.square(np.clip(prediction, 1e-12, 1 - 1e-12) - means).mean()
        regret = (means.max(1) - means[np.arange(len(means)), prediction.argmax(1)]).mean()
        np.testing.assert_allclose(
            [brier, regret],
            [float(metrics["brier_excess"]), float(metrics["greedy_policy_regret"])],
            atol=1e-14,
        )
    aggregates = []
    for (policy, cell, model), group in sorted(grouped.items()):
        aggregate = dict(policy=policy, cell=cell, model=model, seeds=4)
        for metric in METRICS:
            values = [float(r[metric]) for r in group if r[metric] != ""]
            aggregate[metric + "_mean"] = float(np.mean(values)) if values else ""
            aggregate[metric + "_std"] = float(np.std(values, ddof=1)) if values else ""
        aggregates.append(aggregate)
    output.mkdir(parents=True)
    with (output / "all_models.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    lines = [
        "# Fixed replay diagnostic: all declared results",
        "",
        "Four development worlds, one-pass 4,000 selected observations per fit. Descriptive means only; no online performance or significance claim.",
        "",
        "The fixed representative is width25/lr.01. Every declared member is reported below; no best-bank member is selected. Ensemble means average predictions before taking argmax.",
        "",
    ]
    sections = [
        ("Fixed representative and ridge", lambda r: r["model"] in {"width25_lr0.01", "ridge"}),
        ("Mean-prediction ensembles", lambda r: r["model"] == "ensemble_mean_prediction"),
    ]
    for heading, predicate in sections:
        lines += [
            f"## {heading}",
            "",
            "| Logger | Cell | Brier excess | Log-loss excess | Greedy regret | Saturation | Mean step norm | Max step norm (mean over seeds) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in aggregates:
            if predicate(row):
                values = []
                for metric in (
                    "brier_excess",
                    "log_loss_excess",
                    "greedy_policy_regret",
                    "saturation_fraction",
                    "step_norm_mean",
                    "step_norm_max",
                ):
                    value = row[metric + "_mean"]
                    values.append(f"{value:.6f}" if value != "" else "—")
                lines.append(f"| {row['policy']} | {row['cell']} | " + " | ".join(values) + " |")
        lines.append("")
    for policy in ("uniform", "context_biased"):
        for cell in sorted({r["cell"] for r in aggregates if r["cell"] != "ridge_same_log"}):
            lines += [
                f"## {policy}: {cell}",
                "",
                "| Member | Brier excess | Greedy regret | Saturation | Mean step norm | Max step norm (mean over seeds) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for row in aggregates:
                if (
                    row["policy"] == policy
                    and row["cell"] == cell
                    and row["model"].startswith("width")
                ):
                    values = [
                        f"{row[metric + '_mean']:.6f}"
                        for metric in (
                            "brier_excess",
                            "greedy_policy_regret",
                            "saturation_fraction",
                            "step_norm_mean",
                            "step_norm_max",
                        )
                    ]
                    lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
            lines.append("")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = dict(
        status="completed",
        input_manifest_sha256=sha(source / "manifest.json"),
        analysis_script_sha256=sha(Path(__file__)),
        verified_checkpoints=len(runs),
        recomputed_primary_metrics=len(runs),
        all_model_groups=len(aggregates),
        outputs={name: sha(output / name) for name in ("all_models.csv", "report.md")},
    )
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

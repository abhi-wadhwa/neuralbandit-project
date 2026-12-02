"""Post-hoc expert-coverage decomposition of completed, matched run artifacts.

Reads evaluator-only snapshots; never retrains agents or changes experiment sources.
Means are over the regular diagnostic grid, not all online rounds.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuralbandit.analysis.aggregate import discover_runs, sha256
from neuralbandit.analysis.statistics import paired_bootstrap

METRICS = (
    "oracle_value",
    "context_expert_oracle_value",
    "best_fixed_expert_value",
    "selector_weighted_greedy_value",
    "coverage_gap",
    "context_specialist_gap",
    "fixed_expert_selection_gap",
    "total_opportunity_gap",
    "exploration_cost",
    "policy_expected_regret",
)


def decompose(values, probabilities, oracle, uniform_value, epsilon):
    values, probabilities = np.asarray(values), np.asarray(probabilities)
    if values.ndim != 2 or values.shape != probabilities.shape or len(values) == 0:
        raise ValueError("expert values and probabilities need matching nonempty matrices")
    if not np.isfinite(values).all() or not np.isfinite(probabilities).all():
        raise ValueError("nonfinite values or probabilities")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("invalid expert probabilities")
    expert_means = values.mean(axis=0)
    winner = int(expert_means.argmax())
    best_fixed = float(expert_means[winner])
    per_context_best = float(values.max(axis=1).mean())
    chosen = float(np.sum(probabilities * values, axis=1).mean())
    oracle_mean = float(np.mean(oracle))
    exploration = float(epsilon * (chosen - np.mean(uniform_value)))
    result = {
        "oracle_value": oracle_mean,
        "context_expert_oracle_value": per_context_best,
        "best_fixed_expert_value": best_fixed,
        "best_fixed_expert_index": winner,
        "selector_weighted_greedy_value": chosen,
        "coverage_gap": oracle_mean - per_context_best,
        "context_specialist_gap": per_context_best - best_fixed,
        "fixed_expert_selection_gap": best_fixed - chosen,
        "total_opportunity_gap": per_context_best - chosen,
        "exploration_cost": exploration,
        "policy_expected_regret": oracle_mean
        - ((1 - epsilon) * chosen + epsilon * np.mean(uniform_value)),
    }
    assert result["coverage_gap"] >= -1e-12
    assert result["context_specialist_gap"] >= -1e-12
    np.testing.assert_allclose(
        result["policy_expected_regret"],
        result["coverage_gap"]
        + result["context_specialist_gap"]
        + result["fixed_expert_selection_gap"]
        + result["exploration_cost"],
        atol=1e-12,
    )
    return result


def validate_toy_decomposition():
    # A fixed expert can achieve .5, whereas a clairvoyant expert switcher gets 1.
    values = np.array([[1.0, 0.0], [0.0, 1.0]])
    uniform_q = np.full((2, 2), 0.5)
    first = decompose(values, uniform_q, [1.0, 1.0], [0.5, 0.5], 0.1)
    assert first["context_specialist_gap"] == 0.5
    assert first["fixed_expert_selection_gap"] == 0
    # An adaptive selector can outperform the best fixed expert, making its gap negative.
    second = decompose(values, values, [1.0, 1.0], [0.5, 0.5], 0.1)
    assert second["fixed_expert_selection_gap"] == -0.5
    assert second["total_opportunity_gap"] == 0


def write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write empty analysis table")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, grouping):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in grouping)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        output = dict(zip(grouping, key, strict=True))
        output["n_seeds"] = len(group)
        output["mean_snapshot_count"] = float(np.mean([r["snapshot_count"] for r in group]))
        for metric in METRICS:
            output[metric + "_mean"] = float(np.mean([r[metric] for r in group]))
            output[metric + "_std"] = (
                float(np.std([r[metric] for r in group], ddof=1)) if len(group) > 1 else None
            )
        opportunity = output["total_opportunity_gap_mean"]
        output["context_specialist_fraction_of_mean_opportunity"] = (
            output["context_specialist_gap_mean"] / opportunity if opportunity > 1e-12 else None
        )
        result.append(output)
    return result


def analyze(input_dir: Path, output: Path):
    validate_toy_decomposition()
    manifest_path = input_dir / "sweep_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("analysis requires a completed sweep")
    records, warnings, provenance = discover_runs([input_dir])
    if warnings:
        raise ValueError(f"unexpected input completeness warnings: {warnings}")
    if output.exists():
        raise FileExistsError("choose a new output; do not overwrite completed analysis")
    per_run, per_regime = [], []
    input_hashes = []
    for record in records:
        summary = record.summary
        config = summary["config"]
        if config["agent"]["name"] not in {"neuralbandit1", "neuralbandit2"}:
            continue
        diagnostic_path = record.path / "diagnostics.npz"
        with np.load(diagnostic_path, allow_pickle=False) as data:
            rounds = data["rounds"]
            keep = rounds % config["logging"]["interval"] == 0
            rounds = rounds[keep]
            values = data["greedy_expected_rewards"][keep]
            q = data["model_probabilities"][keep]
            oracle = data["oracle_expected_reward"][keep]
            uniform = data["uniform_expected_reward"][keep]
            saved_opportunity = data["selector_opportunity_gap"][keep]
            saved_regret = data["policy_expected_regret"][keep]
        expected_rounds = np.arange(0, summary["horizon"], config["logging"]["interval"])
        np.testing.assert_array_equal(rounds, expected_rounds)
        np.testing.assert_allclose(
            saved_opportunity, values.max(axis=1) - np.sum(values * q, axis=1), atol=1e-12
        )
        epsilon = config["agent"]["action_exploration"]
        common = {
            "run_id": summary["run_id"],
            "environment": summary["environment"],
            "algorithm": summary["algorithm"],
            "seed": summary["seed"],
            "horizon": summary["horizon"],
        }
        decomposition = decompose(values, q, oracle, uniform, epsilon)
        np.testing.assert_allclose(
            decomposition["policy_expected_regret"], saved_regret.mean(), atol=1e-12
        )
        per_run.append({**common, "snapshot_count": len(rounds), **decomposition})
        boundaries = [
            0,
            *(event["round"] for event in summary["change_events"]),
            summary["horizon"],
        ]
        for regime, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            keep = (rounds >= start) & (rounds < end)
            if not keep.any():
                raise ValueError("a regime has no diagnostic snapshots")
            per_regime.append(
                {
                    **common,
                    "regime": regime,
                    "start_round": start,
                    "end_round": end,
                    "snapshot_count": int(keep.sum()),
                    **decompose(values[keep], q[keep], oracle[keep], uniform[keep], epsilon),
                }
            )
        input_hashes.append(
            {"path": str(diagnostic_path.resolve()), "sha256": sha256(diagnostic_path)}
        )
    if not per_run:
        raise ValueError("no supported neural committee runs")
    all_methods = sorted({row["algorithm"] for row in per_run})
    pairs, pair_details = [], []
    for environment in sorted({row["environment"] for row in per_run}):
        subset = [row for row in per_run if row["environment"] == environment]
        baseline = {row["seed"]: row for row in subset if row["algorithm"] == "nb2_original"}
        for method in all_methods:
            candidate = {row["seed"]: row for row in subset if row["algorithm"] == method}
            if method == "nb2_original":
                continue
            for metric in METRICS:
                stats = paired_bootstrap(
                    {s: row[metric] for s, row in baseline.items()},
                    {s: row[metric] for s, row in candidate.items()},
                )
                interval = stats["confidence_interval"] or [None, None]
                identity = {
                    "environment": environment,
                    "algorithm": method,
                    "metric": metric,
                    "baseline": "nb2_original",
                }
                pairs.append(
                    {
                        **identity,
                        "n_pairs": stats["n_pairs"],
                        "candidate_minus_baseline": stats["mean_difference"],
                        "ci_low": interval[0],
                        "ci_high": interval[1],
                    }
                )
                pair_details.append({**identity, **stats})
    run_aggregates = aggregate(per_run, ["environment", "algorithm"])
    regime_aggregates = aggregate(per_regime, ["environment", "algorithm", "regime"])
    output.mkdir(parents=True)
    for name, rows in [
        ("per_run", per_run),
        ("per_regime", per_regime),
        ("aggregates", run_aggregates),
        ("regime_aggregates", regime_aggregates),
        ("paired_differences", pairs),
    ]:
        write_csv(output / f"{name}.csv", rows)
    report = {
        "status": "posthoc_descriptive_mechanism_analysis",
        "n_runs": len(per_run),
        "source_code_hashes": sorted({record.summary["code_hash"] for record in records}),
        "script_sha256": sha256(Path(__file__)),
        "input_manifest_sha256": sha256(manifest_path),
        "snapshot_rule": "equal mean over regular pre-update diagnostic grid; exclude off-grid forced terminal observation",
        "comparators": {
            "coverage_gap": "mean_t max_a mu_ta - mean_t max_m V_tm",
            "context_specialist_gap": "mean_t max_m V_tm - max_m mean_t V_tm",
            "fixed_expert_selection_gap": "max_m mean_t V_tm - mean_t sum_m q_tm V_tm; may be negative",
            "V_tm": "expected reward of expert m's greedy action at observed context t on this run's bank trajectory",
        },
        "limitations": [
            "Current expert opportunity comparator can select a different expert using hidden expected rewards at every context.",
            "Context-specialist gap combines contextual specialization and temporal variation of the evolving experts; it is not a pure measure of contextual gating benefit.",
            "Fixed expert hindsight benchmark is optimistic and chosen on these same sparse snapshots; no independent expert-selection validation.",
            "Each method's bank evolves on its own action/feedback trajectory. These are not independently trained counterfactual experts.",
            "Means cover sampled contexts only; irregular regime boundaries and changing functions prevent interpreting them as exact full-round averages.",
            "Per-regime best expert may change by regime, using evaluator-only boundaries. This is a descriptive oracle, not information available to learners.",
            "Bootstrap intervals are exploratory pointwise paired-seed intervals without multiplicity correction or confirmatory significance claims.",
            "A negative fixed-expert selection gap can make the specialist fraction exceed one; this is not an error or a bounded attribution percentage.",
        ],
        "aggregates": run_aggregates,
        "paired_comparisons": pair_details,
        "source_files": provenance + input_hashes,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Expert coverage and attainable selector comparisons",
        "",
        "**Post-hoc descriptive analysis.** The context-dependent expert oracle is not the same comparator as the best fixed expert.",
        "",
        "`V_tm` is each current expert's greedy-action expected reward. The decomposition is:",
        "",
        "`policy regret = coverage gap + context-specialist gap + fixed-expert selection gap + signed exploration cost`.",
        "",
        "Context-specialist gap also includes temporal variation of the evolving bank; fixed-expert selection gap can be negative.",
        "",
        f"Analyzed {len(per_run)} completed neural runs, with paired whole seeds and regular-grid snapshots only.",
        "",
        "| Environment | Method | Seeds | Coverage gap | Specialist gap | Fixed-expert gap | Total opportunity gap | Specialist/opportunity |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in run_aggregates:
        fraction = row["context_specialist_fraction_of_mean_opportunity"]
        fraction_text = f"{fraction:.1%}" if fraction is not None else "NA"
        lines.append(
            f"| {row['environment']} | {row['algorithm']} | {row['n_seeds']} | "
            f"{row['coverage_gap_mean']:.4f} | {row['context_specialist_gap_mean']:.4f} | "
            f"{row['fixed_expert_selection_gap_mean']:.4f} | {row['total_opportunity_gap_mean']:.4f} | {fraction_text} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        *["- " + item for item in report["limitations"]],
        "",
        "`per_regime.csv` repeats the decomposition inside each observed regime. `regime_aggregates.csv` keeps seed counts explicit; "
        "late irregular regimes can have fewer seeds. `paired_differences.csv` compares run-level metrics with original NB2. "
        "Positive gap differences mean more gap, not better performance. No individual snapshot is treated as an independent replicate.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "runs": len(per_run),
                "regime_rows": len(per_regime),
                "methods": all_methods,
                "output": str(output.resolve()),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("runs/methodology_v2"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/methodology_expert_coverage")
    )
    args = parser.parse_args()
    analyze(args.input, args.output)

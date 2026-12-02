"""Read-only learning-dynamics audit of the completed confirmation cohort."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_methodology_study import validate_rich, write_csv
from scipy.stats import spearmanr

from neuralbandit.analysis.aggregate import discover_runs, group_key, sha256
from neuralbandit.checkpoint import load_checkpoint


def audit(inputs, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    records, warnings, sources = discover_runs(inputs)
    runs, models, benchmarks = [], [], []
    for rec in records:
        s = rec.summary
        key = group_key(s)
        common = dict(
            experiment=key[0],
            environment=key[2],
            algorithm=s["algorithm"],
            seed=s["seed"],
            run_id=s["run_id"],
        )
        base = {
            **common,
            "regret": s["cumulative_regret"],
            "reward": s["cumulative_reward"],
            "expected_reward": s["expected_cumulative_reward"],
            "best_fixed_action_expected_reward": s["best_fixed_action_expected_reward"],
            "uniform_expected_reward": s["uniform_policy_expected_reward"],
            "dynamic_oracle_expected_reward": s["dynamic_oracle_expected_reward"],
            "expected_advantage_over_fixed_action": s["expected_cumulative_reward"]
            - s["best_fixed_action_expected_reward"],
            "expected_advantage_over_uniform": s["expected_cumulative_reward"]
            - s["uniform_policy_expected_reward"],
            "horizon": s["horizon"],
        }
        cp = rec.path / "checkpoint.pt"
        checkpoint = load_checkpoint(cp)
        if any(
            checkpoint[field] != s[field] for field in ("code_hash", "config_hash", "data_hash")
        ):
            raise ValueError("Checkpoint identity mismatch")
        reward, regret = np.asarray(checkpoint["rewards"]), np.asarray(checkpoint["regrets"])
        if len(regret) != s["horizon"] or not np.isclose(regret.sum(), s["cumulative_regret"]):
            raise ValueError("Checkpoint regret mismatch")
        qlen = len(regret) // 4
        base.update(
            first_quarter_regret_rate=float(regret[:qlen].mean()),
            last_quarter_regret_rate=float(regret[-qlen:].mean()),
            first_quarter_reward_rate=float(reward[:qlen].mean()),
            last_quarter_reward_rate=float(reward[-qlen:].mean()),
        )
        sources.append(dict(path=str(cp.resolve()), sha256=sha256(cp), kind="checkpoint"))
        if s["config"]["agent"]["name"] == "linucb":
            benchmarks.append(base)
            continue
        path = rec.path / "diagnostics.npz"
        with np.load(path, allow_pickle=False) as loaded:
            data = dict(loaded)
        validate_rich(data)
        sources.append(dict(path=str(path.resolve()), sha256=sha256(path), kind="diagnostics"))
        predictions, mu, q = (
            data["predictions"],
            data["expected_rewards"],
            data["model_probabilities"],
        )
        greedy = predictions.argmax(2)
        scores = np.take_along_axis(mu, greedy, axis=1)
        derivative = predictions * (1 - predictions)
        discrepancy = np.abs(predictions - mu[:, None, :])
        committee = s["config"]["agent"]["committee"]
        specs = [
            (width, rate)
            for width in committee["hidden_sizes"]
            for rate in committee["learning_rates"]
        ]
        phase_masks = {
            "all": np.ones(len(q), dtype=bool),
            "first_quarter": data["rounds"] < qlen,
            "last_quarter": data["rounds"] >= s["horizon"] - qlen,
        }
        phase_scores = {}
        for phase, mask in phase_masks.items():
            if not mask.any():
                raise ValueError("Missing quarter diagnostic observations")
            p = q[mask]
            score = scores[mask]
            phase_scores[phase] = score.mean(0)
            global_best = float(score.mean(0).max())
            dynamic_best = float(score.max(1).mean())
            selected = float((p * score).sum(1).mean())
            oracle = float(mu[mask].max(1).mean())
            values = {
                "best_fixed_current_model_score": global_best,
                "dynamic_current_bank_score": dynamic_best,
                "selector_weighted_greedy_score": selected,
                "oracle_action_score": oracle,
                "global_model_hindsight_gap": global_best - selected,
                "context_specialization_or_rankchange_gap": dynamic_best - global_best,
                "current_bank_coverage_gap": oracle - dynamic_best,
                "selector_dynamic_bank_gap": dynamic_best - selected,
                "weighted_brier": float((p * data["model_brier_excess"][mask]).sum(1).mean()),
                "weighted_saturation": float(
                    (p * data["model_saturation_fraction"][mask]).sum(1).mean()
                ),
                "unweighted_saturation": float(data["model_saturation_fraction"][mask].mean()),
                "weighted_wrong_flat_output_fraction": float(
                    (p * ((discrepancy[mask] > 0.25) & (derivative[mask] < 0.01)).mean(2))
                    .sum(1)
                    .mean()
                ),
                "unweighted_output_derivative_mean": float(derivative[mask].mean()),
            }
            base.update({phase + "_" + name: value for name, value in values.items()})
            for index, (width, rate) in enumerate(specs):
                models.append(
                    {
                        **common,
                        "phase": phase,
                        "model_index": index,
                        "width": width,
                        "learning_rate": rate,
                        "selection_probability_mean": float(p[:, index].mean()),
                        "selection_weighted_score_contribution": float(
                            (p[:, index] * score[:, index]).mean()
                        ),
                        "greedy_expected_reward_mean": float(score[:, index].mean()),
                        "greedy_expected_regret_mean": float(
                            (mu[mask].max(1) - score[:, index]).mean()
                        ),
                        "brier_excess_mean": float(data["model_brier_excess"][mask, index].mean()),
                        "saturation_mean": float(
                            data["model_saturation_fraction"][mask, index].mean()
                        ),
                        "output_derivative_mean": float(derivative[mask, index].mean()),
                        "wrong_flat_output_fraction": float(
                            (
                                (discrepancy[mask, index] > 0.25) & (derivative[mask, index] < 0.01)
                            ).mean()
                        ),
                        "oracle_action_hit_fraction": float(
                            (greedy[mask, index] == mu[mask].argmax(1)).mean()
                        ),
                    }
                )
        base["first_last_model_score_rank_spearman"] = float(
            spearmanr(phase_scores["first_quarter"], phase_scores["last_quarter"]).statistic
        )
        runs.append(base)
    grouped = defaultdict(list)
    for row in runs:
        grouped[(row["environment"], row["algorithm"])].append(row)
    correlations = []
    for (environment, algorithm), values in grouped.items():
        for predictor in (
            "all_weighted_saturation",
            "all_weighted_brier",
            "all_global_model_hindsight_gap",
            "all_current_bank_coverage_gap",
            "first_quarter_weighted_brier",
            "first_quarter_weighted_wrong_flat_output_fraction",
        ):
            for target in ("regret", "last_quarter_regret_rate"):
                x = np.array([r[predictor] for r in values])
                y = np.array([r[target] for r in values])
                rho = float(spearmanr(x, y).statistic) if np.ptp(x) > 0 and np.ptp(y) > 0 else None
                correlations.append(
                    dict(
                        environment=environment,
                        algorithm=algorithm,
                        predictor=predictor,
                        target=target,
                        n_seeds=len(values),
                        spearman_rho=rho,
                        interpretation="descriptive within method/environment; latent seed difficulty confounds",
                    )
                )
    output.mkdir(parents=True)
    for name, values in (
        ("per_seed", runs),
        ("per_model_phase", models),
        ("linear_benchmark_per_seed", benchmarks),
        ("seed_correlations", correlations),
    ):
        write_csv(output / f"{name}.csv", values)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    envs = sorted({r["environment"] for r in runs})
    for ax, env in zip(axes, envs, strict=True):
        methods = sorted({r["algorithm"] for r in runs if r["environment"] == env})
        left = np.zeros(len(methods))
        for metric in (
            "all_current_bank_coverage_gap",
            "all_context_specialization_or_rankchange_gap",
            "all_global_model_hindsight_gap",
        ):
            means = [
                np.mean(
                    [
                        r[metric]
                        for r in runs
                        if r["environment"] == env and r["algorithm"] == method
                    ]
                )
                for method in methods
            ]
            ax.barh(methods, means, left=left, label=metric.removeprefix("all_"))
            left += means
        ax.set(title=env, xlabel="Expected reward gap on sparse sampled contexts")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=8, loc="outside lower center")
    figure.suptitle("Descriptive current-bank gaps, not counterfactual training gains")
    figure.savefig(output / "selector_gap_split.png", dpi=160)
    plt.close(figure)
    warnings += [
        "All model scores are measured along each learner's existing training trajectory; a model trained alone would see different data.",
        "Best fixed model is chosen in hindsight from saved scores and is not a valid deployable baseline or full-round cumulative reward.",
        "Dynamic-bank minus best-fixed-model gap combines context specialization and temporal rank changes; sparse logs cannot separate them.",
        "Spearman associations across twenty seeds are descriptive; hidden task difficulty, trajectory selection, and multiple comparisons confound causality.",
        "Output derivative diagnostics do not measure hidden-layer saturation or actual realized gradient norms; hidden activations were not saved.",
        "New dev seeds5000..5009 may be used for diagnosis; reserve final6000..6019 before results and leave4000-series future main study untouched.",
    ]
    report = dict(
        n_runs=len(records),
        n_neural_runs=len(runs),
        warnings=warnings,
        source_files=sources,
        script_sha256=sha256(Path(__file__)),
        imported_analyzer_sha256=sha256(Path(__file__).with_name("analyze_methodology_study.py")),
    )
    (output / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "integrity.json").write_text(
        json.dumps(
            dict(
                artifacts={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
                source_files=sources,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/v3_existing"))
    args = parser.parse_args()
    result = audit(args.input or [Path("runs/confirmation_v2")], args.output)
    print(json.dumps(dict(n_runs=result["n_runs"], output=str(args.output.resolve())), indent=2))

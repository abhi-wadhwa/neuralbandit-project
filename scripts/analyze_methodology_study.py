"""Strict paired analysis of complete methodology sweeps; trusted local artifacts only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neuralbandit.analysis.aggregate import discover_runs, group_key, sha256
from neuralbandit.analysis.statistics import paired_bootstrap
from neuralbandit.checkpoint import load_checkpoint

MODEL_METRICS = (
    "model_saturation_fraction",
    "model_brier_excess",
    "model_expected_brier",
    "model_expected_log_loss",
)
SNAPSHOT_METRICS = (
    "effective_model_count",
    "maximum_model_probability",
    "weighted_action_disagreement",
    "distinct_greedy_actions",
    "conditional_ips_second_moment",
    "marginal_ips_second_moment",
    "ips_second_moment_ratio",
    "bank_approximation_gap",
    "selector_opportunity_gap",
    "exploration_cost",
    "policy_expected_regret",
)


def exact_sign_p(values):
    wins, losses = sum(v > 0 for v in values), sum(v < 0 for v in values)
    n = wins + losses
    return (
        min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
        if n
        else 1.0
    )


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values in original order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    result, previous = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        result[index] = previous
    return result


def curve_metrics(rewards, regrets):
    rewards, regrets = np.asarray(rewards), np.asarray(regrets)
    if len(rewards) != len(regrets) or len(rewards) < 4:
        raise ValueError("Need matched arrays with at least four rounds")
    n, q = len(rewards), len(rewards) // 4
    return dict(
        reward=float(rewards.sum()),
        regret=float(regrets.sum()),
        reward_rate=float(rewards.mean()),
        regret_rate=float(regrets.mean()),
        cumulative_reward_auc_normalized=float(np.cumsum(rewards).sum() / n**2),
        cumulative_regret_auc_normalized=float(np.cumsum(regrets).sum() / n**2),
        first_quarter_reward_rate=float(rewards[:q].mean()),
        last_quarter_reward_rate=float(rewards[-q:].mean()),
        first_quarter_regret_rate=float(regrets[:q].mean()),
        last_quarter_regret_rate=float(regrets[-q:].mean()),
        quarter_rounds=q,
    )


def factorial_interaction(original, marginal, shared, combined, metric):
    """Positive means combined benefit exceeds the sum of individual benefits."""
    if metric == "regret":
        return marginal + shared - combined - original
    if metric == "reward":
        return combined - marginal - shared + original
    raise ValueError("Unsupported interaction metric")


def validate_rich(data):
    required = {
        "rounds",
        "predictions",
        "expected_rewards",
        "model_probabilities",
        "marginal_action_probabilities",
        *MODEL_METRICS,
        *SNAPSHOT_METRICS,
    }
    if not required <= set(data):
        raise ValueError(f"Missing rich diagnostics: {sorted(required - set(data))}")
    for field in required:
        if not np.isfinite(data[field]).all():
            raise ValueError(f"Nonfinite diagnostic: {field}")
    predictions, mu, p = data["predictions"], data["expected_rewards"], data["model_probabilities"]
    if (
        predictions.ndim != 3
        or mu.shape != (predictions.shape[0], predictions.shape[2])
        or p.shape != predictions.shape[:2]
    ):
        raise ValueError("Invalid diagnostic tensor shapes")
    if (
        np.any((predictions < 0) | (predictions > 1))
        or np.any((mu < 0) | (mu > 1))
        or np.any(p < 0)
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Invalid diagnostic bounds/probabilities")
    if len(data["rounds"]) != len(p) or np.any(np.diff(data["rounds"]) <= 0):
        raise ValueError("Invalid diagnostic timestamps")
    for field in MODEL_METRICS:
        if data[field].shape != p.shape:
            raise ValueError(f"Invalid model diagnostic shape: {field}")
    for field in SNAPSHOT_METRICS:
        if data[field].shape != (len(p),):
            raise ValueError(f"Invalid scalar diagnostic shape: {field}")
    mixture = data["marginal_action_probabilities"]
    if mixture.shape != mu.shape or np.any(mixture <= 0) or not np.allclose(mixture.sum(axis=1), 1):
        raise ValueError("Invalid marginal action probabilities")
    gap = (
        data["bank_approximation_gap"] + data["selector_opportunity_gap"] + data["exploration_cost"]
    )
    if not np.allclose(gap, data["policy_expected_regret"], atol=1e-9):
        raise ValueError("Expected regret gap decomposition failed")
    if not np.allclose(
        mu.max(axis=1) - (mixture * mu).sum(axis=1), data["policy_expected_regret"], atol=1e-9
    ):
        raise ValueError("Policy regret disagrees with expected rewards")
    if not np.allclose(
        ((predictions - mu[:, None, :]) ** 2).mean(axis=2), data["model_brier_excess"], atol=1e-9
    ):
        raise ValueError("Brier excess disagrees with predictions")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def analyze(
    inputs,
    output,
    primary_candidate="nb2_marginal_shared",
    primary_environment="synthetic_irregular",
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new analysis output directory")
    records, warnings, sources = discover_runs([Path(p) for p in inputs])
    per_seed, snapshots, by_rate, event_rows = [], [], [], []
    curves = defaultdict(list)
    for rec in records:
        s, key = rec.summary, group_key(rec.summary)
        common = dict(
            experiment=key[0],
            track=key[1],
            environment=key[2],
            algorithm=s["algorithm"],
            seed=s["seed"],
            run_id=s["run_id"],
        )
        cp = rec.path / "checkpoint.pt"
        checkpoint = load_checkpoint(cp)
        if checkpoint["completed_rounds"] != s["horizon"] or any(
            checkpoint[k] != s[k] for k in ("config_hash", "data_hash", "code_hash")
        ):
            raise ValueError(f"Checkpoint identity/completion mismatch: {cp}")
        reward, regret = np.asarray(checkpoint["rewards"]), np.asarray(checkpoint["regrets"])
        if (
            len(reward) != s["horizon"]
            or len(regret) != len(reward)
            or not np.isfinite(reward).all()
            or not np.isfinite(regret).all()
        ):
            raise ValueError(f"Invalid per-round arrays: {cp}")
        if not np.isclose(reward.sum(), s["cumulative_reward"]) or not np.isclose(
            regret.sum(), s["cumulative_regret"]
        ):
            raise ValueError(f"Checkpoint counters disagree: {cp}")
        expected = s["expected_cumulative_reward"]
        action_totals = np.asarray(s["expected_action_totals"])
        if not np.isfinite(action_totals).all() or not np.isclose(
            s["dynamic_oracle_expected_reward"] - expected, s["cumulative_regret"]
        ):
            raise ValueError("Expected-reward identity mismatch")
        if not np.isclose(
            action_totals.max(), s["best_fixed_action_expected_reward"]
        ) or not np.isclose(action_totals.mean(), s["uniform_policy_expected_reward"]):
            raise ValueError("Static comparator mismatch")
        row = {
            **common,
            **curve_metrics(reward, regret),
            "horizon": len(reward),
            "expected_reward": expected,
            "dynamic_oracle_expected_reward": s["dynamic_oracle_expected_reward"],
            "best_fixed_action_expected_reward": s["best_fixed_action_expected_reward"],
            "uniform_policy_expected_reward": s["uniform_policy_expected_reward"],
            "expected_reward_minus_best_fixed": expected - s["best_fixed_action_expected_reward"],
            "expected_reward_minus_uniform": expected - s["uniform_policy_expected_reward"],
            "rounds_per_second": s["rounds_per_second"],
            "elapsed_seconds": s["elapsed_seconds"],
        }
        for name, value in (s.get("network_ips_diagnostics") or {}).items():
            row["network_ips_" + name] = value
        sources.append(dict(path=str(cp.resolve()), sha256=sha256(cp), kind="checkpoint"))
        changes = s.get("change_events", [])
        post_regret, post_rounds, eligible, censored, recovered = 0.0, 0, 0, 0, []
        for i, e in enumerate(changes):
            at = e["round"]
            end = min(at + 5000, changes[i + 1]["round"] if i + 1 < len(changes) else len(regret))
            if end - at != e["post_change_window_rounds"] or not np.isclose(
                regret[at:end].sum(), e["post_change_regret"]
            ):
                raise ValueError("Change-event counter mismatch")
            post_regret += e["post_change_regret"]
            post_rounds += end - at
            applicable = e.get("recovery_applicable", False)
            eligible += int(applicable)
            censored += int(applicable and e["recovery_censored"])
            if applicable and not e["recovery_censored"]:
                recovered.append(e["recovery_round"] - at)
            event_rows.append({**common, **e, "observation_window_rounds": end - at})
        row.update(
            post_change_regret=post_regret if changes else None,
            post_change_regret_rate=post_regret / post_rounds if post_rounds else None,
            post_change_rounds=post_rounds,
            recovery_eligible_events=eligible,
            recovery_censored_events=censored,
            recovery_observed_events=len(recovered),
            recovered_fraction=len(recovered) / eligible if eligible else None,
            recovery_time_mean_observed_only=float(np.mean(recovered)) if recovered else None,
        )
        npz = rec.path / "diagnostics.npz"
        if npz.exists():
            sources.append(dict(path=str(npz.resolve()), sha256=sha256(npz), kind="diagnostics"))
            with np.load(npz, allow_pickle=False) as loaded:
                data = dict(loaded)
            if s["config"]["agent"]["name"] in {"neuralbandit1", "neuralbandit2"}:
                validate_rich(data)
                p = data["model_probabilities"]
                for i, t in enumerate(data["rounds"]):
                    snapshot = {
                        **common,
                        "round_zero_based_pre_update": int(t),
                        **{field: float(data[field][i]) for field in SNAPSHOT_METRICS},
                    }
                    for field in MODEL_METRICS:
                        snapshot[field + "_unweighted"] = float(data[field][i].mean())
                        snapshot[field + "_weighted"] = float(p[i] @ data[field][i])
                    snapshots.append(snapshot)
                for field in SNAPSHOT_METRICS:
                    row[field + "_snapshot_mean"] = float(data[field].mean())
                for field in MODEL_METRICS:
                    row[field + "_unweighted_snapshot_mean"] = float(data[field].mean())
                    row[field + "_weighted_snapshot_mean"] = float(
                        (p * data[field]).sum(axis=1).mean()
                    )
                committee = s["config"]["agent"]["committee"]
                specs = [
                    (h, lr) for h in committee["hidden_sizes"] for lr in committee["learning_rates"]
                ]
                if len(specs) != p.shape[1]:
                    raise ValueError("Committee configuration/model order mismatch")
                for rate in sorted(set(lr for _, lr in specs)):
                    mask = np.array([lr == rate for _, lr in specs])
                    mass = p[:, mask].sum(axis=1)
                    by = {
                        **common,
                        "learning_rate": rate,
                        "models_in_group": int(mask.sum()),
                        "selection_mass_snapshot_mean": float(mass.mean()),
                    }
                    for field in MODEL_METRICS:
                        by[field + "_unweighted"] = float(data[field][:, mask].mean())
                        by[field + "_conditional_weighted"] = float(
                            ((p[:, mask] * data[field][:, mask]).sum(axis=1) / mass).mean()
                        )
                    by_rate.append(by)
        elif s["config"]["agent"]["name"] in {"neuralbandit1", "neuralbandit2"}:
            raise ValueError(f"Missing neural diagnostics: {npz}")
        per_seed.append(row)
        indices = np.unique(
            np.r_[
                np.linspace(0, len(regret) - 1, min(201, len(regret)), dtype=int), len(regret) - 1
            ]
        )
        curves[(*key, s["algorithm"])].append((indices + 1, np.cumsum(regret)[indices]))

    groups = defaultdict(list)
    for row in per_seed:
        groups[(row["experiment"], row["track"], row["environment"])].append(row)
    comparisons, factorial_rows, factorial_summaries = [], [], []
    for key, rows in sorted(groups.items()):
        methods = defaultdict(dict)
        for row in rows:
            methods[row["algorithm"]][row["seed"]] = row
        if "nb2_original" not in methods:
            raise ValueError(f"Missing original comparator in {key}")
        factorial_names = ("nb2_original", "nb2_marginal", "nb2_shared", primary_candidate)
        if all(name in methods for name in factorial_names):
            for metric in ("regret", "reward"):
                values = {
                    seed: factorial_interaction(
                        *(methods[name][seed][metric] for name in factorial_names), metric
                    )
                    for seed in methods["nb2_original"]
                }
                for seed, value in values.items():
                    factorial_rows.append(
                        dict(
                            experiment=key[0],
                            track=key[1],
                            environment=key[2],
                            seed=seed,
                            metric=metric,
                            interaction_benefit=value,
                        )
                    )
                stats = paired_bootstrap(dict.fromkeys(values, 0.0), values)
                factorial_summaries.append(
                    dict(
                        experiment=key[0],
                        track=key[1],
                        environment=key[2],
                        metric=metric,
                        interpretation="descriptive interaction; positive is super-additive benefit",
                        n_seeds=len(values),
                        mean_interaction=stats["mean_difference"],
                        confidence_interval=stats["confidence_interval"],
                        seed_values=values,
                    )
                )
        pairs = [("nb2_original", method) for method in sorted(methods) if method != "nb2_original"]
        pairs += [
            (baseline, primary_candidate)
            for baseline in ("nb2_marginal", "nb2_shared", "nb2_uniform_marginal")
            if baseline in methods
            and primary_candidate in methods
            and baseline != primary_candidate
        ]
        for baseline, method in pairs:
            base, candidate = methods[baseline], methods[method]
            for metric, sign in (("regret", -1), ("reward", 1), ("post_change_regret_rate", -1)):
                if any(r[metric] is None for r in [*base.values(), *candidate.values()]):
                    continue
                stats = paired_bootstrap(
                    {k: sign * v[metric] for k, v in base.items()},
                    {k: sign * v[metric] for k, v in candidate.items()},
                )
                diffs = np.array(stats["differences"])
                primary = (
                    baseline == "nb2_original"
                    and method == primary_candidate
                    and key[2] == primary_environment
                    and metric == "regret"
                )
                ci = stats["confidence_interval"] or [None, None]
                comparisons.append(
                    dict(
                        experiment=key[0],
                        track=key[1],
                        environment=key[2],
                        candidate=method,
                        baseline=baseline,
                        metric=metric,
                        primary=primary,
                        effect_direction="positive favors candidate",
                        n_pairs=len(diffs),
                        mean_benefit=float(diffs.mean()),
                        benefit_seed_sd=float(diffs.std(ddof=1)) if len(diffs) > 1 else None,
                        median_benefit=float(np.median(diffs)),
                        minimum_benefit=float(diffs.min()),
                        maximum_benefit=float(diffs.max()),
                        ci_low=ci[0],
                        ci_high=ci[1],
                        wins=int((diffs > 0).sum()),
                        ties=int((diffs == 0).sum()),
                        losses=int((diffs < 0).sum()),
                        exact_sign_p=exact_sign_p(diffs),
                        holm_secondary_p=None,
                        seeds=";".join(map(str, stats["seeds"])),
                        seed_benefits=";".join(map(str, stats["differences"])),
                    )
                )
    primary_rows = [r for r in comparisons if r["primary"]]
    if len(primary_rows) > 1:
        raise ValueError(f"Ambiguous primary comparison across experiments: {len(primary_rows)}")
    if not primary_rows:
        warnings.append(
            "Preregistered primary comparison is unavailable: required environment/candidate absent. No primary result is manufactured."
        )
    secondary = [r for r in comparisons if not r["primary"] and r["metric"] in {"regret", "reward"}]
    for row, pvalue in zip(
        secondary, holm_adjust([r["exact_sign_p"] for r in secondary]), strict=True
    ):
        row["holm_secondary_p"] = pvalue
    output.mkdir(parents=True)
    for name, values in (
        ("per_seed", per_seed),
        ("comparisons", comparisons),
        ("snapshots", snapshots),
        ("learning_rate_metrics", by_rate),
        ("change_events", event_rows),
        ("factorial_interactions_per_seed", factorial_rows),
    ):
        write_csv(output / f"{name}.csv", values)
    figure_paths = []
    for index, (key, _rows) in enumerate(sorted(groups.items())):
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for curve_key, replicates in sorted(curves.items()):
            if curve_key[:3] != key:
                continue
            values = np.array([r[1] for r in replicates])
            (line,) = ax.plot(replicates[0][0], values.mean(axis=0), label=curve_key[3])
            if len(values) > 1:
                sd = values.std(axis=0, ddof=1)
                ax.fill_between(
                    replicates[0][0],
                    values.mean(axis=0) - sd,
                    values.mean(axis=0) + sd,
                    alpha=0.10,
                    color=line.get_color(),
                )
        ax.set(
            xlabel="Completed rounds",
            ylabel="Cumulative pseudo-regret",
            title=" / ".join(key)
            + "\nMean and sample SD across seeds; bands are not confidence intervals",
        )
        ax.legend(fontsize=8)
        filename = f"regret_curves_{index}.png"
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
        figure_paths.append(filename)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    effects = [
        r
        for r in comparisons
        if r["metric"] == "regret"
        and r["environment"] == primary_environment
        and r["baseline"] == "nb2_original"
    ]
    for i, row in enumerate(effects):
        ax.scatter(
            [float(v) for v in row["seed_benefits"].split(";")],
            np.full(row["n_pairs"], i),
            alpha=0.65,
            s=20,
        )
        ax.scatter(row["mean_benefit"], i, color="black", marker="D")
    ax.axvline(0, color="grey", linestyle="--")
    if not effects:
        ax.text(0.5, 0.5, "Primary environment unavailable", transform=ax.transAxes, ha="center")
    ax.set(
        yticks=range(len(effects)),
        yticklabels=[r["candidate"] for r in effects],
        xlabel="Original minus candidate cumulative pseudo-regret",
        title="Observed paired-seed benefits on "
        + primary_environment
        + "\nBlack diamond = mean; positive favors candidate",
    )
    fig.savefig(output / "paired_regret_benefits.png", dpi=160)
    plt.close(fig)
    figure_paths.append("paired_regret_benefits.png")
    diagnostic_methods = defaultdict(list)
    for row in per_seed:
        if (
            row["environment"] == primary_environment
            and "bank_approximation_gap_snapshot_mean" in row
        ):
            diagnostic_methods[row["algorithm"]].append(row)
    if diagnostic_methods:
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        labels = sorted(diagnostic_methods)
        for offset, metric in enumerate(
            ("bank_approximation_gap", "selector_opportunity_gap", "exploration_cost")
        ):
            values = [
                np.mean([r[metric + "_snapshot_mean"] for r in diagnostic_methods[label]])
                for label in labels
            ]
            ax.barh(np.arange(len(labels)) + (offset - 1) * 0.23, values, height=0.23, label=metric)
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Mean expected regret component on sampled contexts",
            title="Descriptive gap decomposition along each learner's trajectory\nDifferent trained banks; components are not causal intervention gains",
        )
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.legend(fontsize=8)
        fig.savefig(output / "snapshot_gap_components.png", dpi=160)
        plt.close(fig)
        figure_paths.append("snapshot_gap_components.png")
    warnings.extend(
        [
            "This fixed diagnostic study is not a full historical reproduction, globally tuned comparison, or novelty certificate.",
            "Snapshots are pre-update, context-specific and equally sample-weighted; trajectory differences are not counterfactual causal gains.",
            "bank_approximation_gap measures current greedy-action coverage of the bank, not irreducible architecture approximation error.",
            "Effective model count here is inverse Simpson 1/sum(p^2), unlike exp(entropy) in the older audit.",
            "Brier excess compares predicted means to evaluator conditional means; it is not a reliability diagram or proof of uncertainty calibration.",
            "IPS second moments concern scalar inverse-propensity weights; they do not equal gradient variance. Compare methods' update weighting explicitly.",
            "The inverse-weight second-moment ratio is not a gradient-variance ratio.",
            "Exploration cost may be negative; only the complete gap decomposition equals policy expected regret.",
            "Recovery means condition on observed recovery; censored and inapplicable events remain separately counted.",
            "Holm correction covers nonprimary final reward/regret contrasts only; post-change contrasts and mechanism metrics are descriptive. Bootstrap intervals are unadjusted.",
            "With ten non-tied seeds the smallest exact two-sided sign p is 2/2^10=0.001953125. In the planned 59-test Holm family, the first 0.05/59 threshold is approximately 0.00084746, so no secondary test can reject at 0.05 even with ten wins. This low-power limitation does not change the frozen family or the single primary contrast; retain effect sizes and descriptive intervals and plan a larger independent cohort.",
            "Exact sign tests ignore ties and test sign balance, not the mean-effect null tested implicitly by some other procedures.",
            "Original final-evaluation seeds100..102 were inspected during design; this study uses its recorded new seeds and remains a diagnostic follow-up.",
        ]
    )
    if any(r["n_pairs"] < 10 for r in comparisons):
        warnings.append(
            "Fewer than ten paired seeds present: do not treat this output as the planned complete ten-seed study."
        )
    primary = primary_rows[0] if primary_rows else None
    report = dict(
        schema_version=1,
        n_runs=len(records),
        primary=primary,
        comparisons=comparisons,
        warnings=warnings,
        source_files=sources,
        script_sha256=sha256(Path(__file__)),
        figures=figure_paths,
        secondary_holm_family_size=len(secondary),
        statistical_unit="whole paired seed",
        factorial_interactions=factorial_summaries,
    )
    (output / "review.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    primary_text = (
        f"Primary cumulative pseudo-regret reduction (original minus candidate): **{primary['mean_benefit']:.3f}**, paired bootstrap interval **[{primary['ci_low']}, {primary['ci_high']}]**; wins/ties/losses **{primary['wins']}/{primary['ties']}/{primary['losses']}** across {primary['n_pairs']} seeds; exact sign p={primary['exact_sign_p']:.6g}."
        if primary
        else "**Primary result unavailable.** The input lacks the required primary environment/candidate; smoke wiring results cannot substitute for it."
    )
    lines = [
        "# Methodology study review",
        "",
        f"Validated {len(records)} completed runs. Primary comparison: `{primary_candidate}` versus `nb2_original` on `{primary_environment}`.",
        "",
        primary_text,
        "",
        "A positive effect favors the candidate. The effect, interval, and sign test answer different statistical questions; no automatic submission-readiness conclusion follows. Holm adjustment covers all nonprimary final reward and regret contrasts across the input experiments/environments; post-change metrics are descriptive.",
        "",
        "## Paired endpoints",
        "",
        "| Environment | Candidate vs baseline | Endpoint | Mean benefit | Interval | Wins/ties/losses | Holm secondary p |",
        "|---|---|---|---:|---|---|---:|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['environment']} | {c['candidate']} vs {c['baseline']} | {c['metric']} | {c['mean_benefit']:.4f} | [{c['ci_low']}, {c['ci_high']}] | {c['wins']}/{c['ties']}/{c['losses']} | {c['holm_secondary_p']} |"
        )
    if factorial_summaries:
        lines += [
            "",
            "## Descriptive factorial interactions",
            "",
            "Regret interaction = marginal + shared - combined - original. Reward interaction = combined - marginal - shared + original. Positive indicates super-additive benefit on the additive endpoint scale. These are paired across the same seed; intervals are descriptive and not part of the Holm endpoint family. This interaction does not identify a unique mechanism from trajectory diagnostics.",
            "",
            "| Environment | Metric | Mean interaction | Descriptive interval |",
            "|---|---|---:|---|",
        ]
        for value in factorial_summaries:
            lines.append(
                f"| {value['environment']} | {value['metric']} | {value['mean_interaction']:.4f} | {value['confidence_interval']} |"
            )
    lines += [
        "",
        "## Metric definitions",
        "",
        "`per_seed.csv` reports expected-reward comparators, quarter performance, within-seed post-change windows, recovery counts, weighted/unweighted model scores, and online throughput. AUC is the sum of the cumulative curve over completed rounds divided by horizon squared; it emphasizes earlier performance. Quarters use floor(horizon/4) rounds. Learning-rate groups follow hidden-size-major, learning-rate-minor model order; weighted subgroup metrics normalize within that subgroup, while selection mass is reported separately.",
        "",
        "All snapshot means give equal weight to saved samples. They are not estimates from independently replicated time steps. Expected regret is evaluator-only. Negative expected reward minus best-fixed-action is possible and is distinct from dynamic pseudo-regret.",
        "",
        "## Limits",
        "",
    ]
    lines += ["- " + w for w in warnings]
    lines += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figure_paths]
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    artifacts = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / "integrity.json").write_text(
        json.dumps(dict(artifacts=artifacts, source_files=sources), indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-candidate", default="nb2_marginal_shared")
    parser.add_argument("--primary-environment", default="synthetic_irregular")
    args = parser.parse_args()
    result = analyze(args.input, args.output, args.primary_candidate, args.primary_environment)
    print(
        json.dumps(
            dict(
                n_runs=result["n_runs"],
                primary=result["primary"],
                output=str(args.output.resolve()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

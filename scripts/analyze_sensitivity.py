"""Exploratory matched-setting sensitivity analysis; never a confirmation study."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_methodology_study import exact_sign_p, holm_adjust, validate_rich, write_csv

from neuralbandit.analysis.aggregate import canonical, discover_runs, group_key, sha256
from neuralbandit.analysis.statistics import paired_bootstrap


def identify_setting(agent):
    epsilon = float(agent["action_exploration"])
    rates = np.asarray(agent["committee"]["learning_rates"], dtype=float)
    if rates.shape != (3,):
        raise ValueError("Expected the declared three-rate bank")
    ratios = rates / np.array([0.01, 0.1, 1.0])
    if not np.allclose(ratios, ratios[0]) or not any(np.isclose(ratios[0], x) for x in (1.0, 0.1)):
        raise ValueError("Unsupported learning-rate multiplier")
    if not any(np.isclose(epsilon, x) for x in (0.005, 0.05)):
        raise ValueError("Unsupported exploration setting")
    weight, feedback = agent["importance_weighting"], agent["selector_feedback"]
    if (weight, feedback) == ("conditional_behavior", "selected_model"):
        method = "original"
    elif (weight, feedback) == ("marginal_behavior", "shared_action"):
        method = "combined"
    else:
        raise ValueError("Sensitivity expects original or combined intervention")
    return method, round(epsilon, 6), round(float(ratios[0]), 6)


def summarize_contrast(common, values, metric):
    result = paired_bootstrap(dict.fromkeys(values, 0.0), values)
    diffs = np.array(result["differences"])
    low, high = result["confidence_interval"] or (None, None)
    return {
        **common,
        "metric": metric,
        "n_pairs": len(diffs),
        "mean_benefit": float(diffs.mean()),
        "median_benefit": float(np.median(diffs)),
        "seed_sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else None,
        "ci_low": low,
        "ci_high": high,
        "wins": int((diffs > 0).sum()),
        "ties": int((diffs == 0).sum()),
        "losses": int((diffs < 0).sum()),
        "exact_sign_p": exact_sign_p(diffs),
        "holm_endpoint_p": None,
        "seeds": ";".join(map(str, result["seeds"])),
        "seed_benefits": ";".join(map(str, result["differences"])),
    }


def analyze(inputs, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    records, warnings, sources = discover_runs([Path(p) for p in inputs])
    per_seed = []
    normalized_agents = set()
    for rec in records:
        s = rec.summary
        agent = s["config"]["agent"]
        if agent["name"] == "linucb":
            key = group_key(s)
            per_seed.append(
                dict(
                    experiment=key[0],
                    track=key[1],
                    environment=key[2],
                    algorithm=s["algorithm"],
                    method="linucb",
                    epsilon=None,
                    learning_rate_multiplier=None,
                    seed=s["seed"],
                    run_id=s["run_id"],
                    horizon=s["horizon"],
                    reward=s["cumulative_reward"],
                    regret=s["cumulative_regret"],
                    reward_rate=s["cumulative_reward"] / s["horizon"],
                    regret_rate=s["cumulative_regret"] / s["horizon"],
                    elapsed_seconds=s["elapsed_seconds"],
                    rounds_per_second=s["rounds_per_second"],
                )
            )
            continue
        method, epsilon, lr = identify_setting(agent)
        normalized = json.loads(json.dumps(agent))
        for field in ("label", "importance_weighting", "selector_feedback", "action_exploration"):
            normalized.pop(field, None)
        normalized["committee"].pop("learning_rates", None)
        normalized_agents.add(canonical(normalized))
        key = group_key(s)
        row = dict(
            experiment=key[0],
            track=key[1],
            environment=key[2],
            algorithm=s["algorithm"],
            method=method,
            epsilon=epsilon,
            learning_rate_multiplier=lr,
            seed=s["seed"],
            run_id=s["run_id"],
            horizon=s["horizon"],
            reward=s["cumulative_reward"],
            regret=s["cumulative_regret"],
            reward_rate=s["cumulative_reward"] / s["horizon"],
            regret_rate=s["cumulative_regret"] / s["horizon"],
            elapsed_seconds=s["elapsed_seconds"],
            rounds_per_second=s["rounds_per_second"],
        )
        file = rec.path / "diagnostics.npz"
        with np.load(file, allow_pickle=False) as loaded:
            data = dict(loaded)
        validate_rich(data)
        p = data["model_probabilities"]
        for field in ("model_saturation_fraction", "model_brier_excess"):
            row[field + "_unweighted"] = float(data[field].mean())
            row[field + "_weighted"] = float((p * data[field]).sum(axis=1).mean())
        for field in (
            "bank_approximation_gap",
            "selector_opportunity_gap",
            "exploration_cost",
            "policy_expected_regret",
            "effective_model_count",
        ):
            row[field] = float(data[field].mean())
        for field, value in (s.get("network_ips_diagnostics") or {}).items():
            if isinstance(value, (int, float)):
                row["network_ips_" + field] = value
        sources.append(dict(path=str(file.resolve()), sha256=sha256(file), kind="diagnostics"))
        per_seed.append(row)
    if len(normalized_agents) != 1:
        raise ValueError("Nonfactorial agent differences found outside the declared interventions")
    groups = defaultdict(list)
    benchmark_groups = defaultdict(list)
    for row in per_seed:
        target = benchmark_groups if row["method"] == "linucb" else groups
        target[(row["experiment"], row["track"], row["environment"])].append(row)
    contrasts, means = [], []
    benchmark_means, interactions = [], []
    expected = {
        (method, eps, lr)
        for method in ("original", "combined")
        for eps in (0.005, 0.05)
        for lr in (0.1, 1.0)
    }
    numeric = (
        "reward",
        "regret",
        "reward_rate",
        "regret_rate",
        "model_saturation_fraction_unweighted",
        "model_saturation_fraction_weighted",
        "model_brier_excess_unweighted",
        "model_brier_excess_weighted",
        "elapsed_seconds",
        "rounds_per_second",
        "bank_approximation_gap",
        "selector_opportunity_gap",
        "exploration_cost",
    )
    for key, rows in sorted(groups.items()):
        cells = defaultdict(dict)
        for row in rows:
            cell = (row["method"], row["epsilon"], row["learning_rate_multiplier"])
            if row["seed"] in cells[cell]:
                raise ValueError("Duplicate factorial cell/seed")
            cells[cell][row["seed"]] = row
        if set(cells) != expected or len({tuple(sorted(seeds)) for seeds in cells.values()}) != 1:
            raise ValueError("Incomplete or unmatched factorial matrix")
        if key in benchmark_groups:
            benchmarks = benchmark_groups[key]
            if sorted(r["seed"] for r in benchmarks) != sorted(next(iter(cells.values()))):
                raise ValueError("LinUCB benchmark seeds differ from factorial cells")
            benchmark = dict(
                experiment=key[0],
                track=key[1],
                environment=key[2],
                method="linucb",
                n_seeds=len(benchmarks),
            )
            for metric in (
                "reward",
                "regret",
                "reward_rate",
                "regret_rate",
                "elapsed_seconds",
                "rounds_per_second",
            ):
                benchmark[metric + "_mean"] = float(np.mean([r[metric] for r in benchmarks]))
            benchmark_means.append(benchmark)
        for (method, eps, lr), seeds in sorted(cells.items()):
            summary = dict(
                experiment=key[0],
                track=key[1],
                environment=key[2],
                method=method,
                epsilon=eps,
                learning_rate_multiplier=lr,
                n_seeds=len(seeds),
            )
            for metric in numeric:
                values = np.array([r[metric] for r in seeds.values()])
                summary[metric + "_mean"] = float(values.mean())
                summary[metric + "_seed_sd"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else None
                )
            means.append(summary)
        for metric, sign in (
            ("reward", 1),
            ("regret", -1),
            ("model_saturation_fraction_weighted", -1),
            ("model_saturation_fraction_unweighted", -1),
            ("rounds_per_second", 1),
        ):
            reference = cells[("original", 0.005, 1.0)]
            reference_combined = cells[("combined", 0.005, 1.0)]
            for method in ("original", "combined"):
                values = {
                    seed: sign
                    * (
                        cells[(method, 0.05, 0.1)][seed][metric]
                        - cells[(method, 0.05, 1.0)][seed][metric]
                        - cells[(method, 0.005, 0.1)][seed][metric]
                        + cells[(method, 0.005, 1.0)][seed][metric]
                    )
                    for seed in reference
                }
                interactions.append(
                    summarize_contrast(
                        dict(
                            experiment=key[0],
                            track=key[1],
                            environment=key[2],
                            method=method,
                            contrast="epsilon_x_learning_rate_interaction_descriptive",
                        ),
                        values,
                        metric,
                    )
                )
            for eps, lr in sorted({(eps, lr) for _, eps, lr in cells}):
                base, candidate = cells[("original", eps, lr)], cells[("combined", eps, lr)]
                common = dict(
                    experiment=key[0],
                    track=key[1],
                    environment=key[2],
                    epsilon=eps,
                    learning_rate_multiplier=lr,
                    favorable_direction="positive; regret/saturation reduction or reward/throughput increase",
                )
                matched = {
                    seed: sign * (candidate[seed][metric] - base[seed][metric]) for seed in base
                }
                contrasts.append(
                    summarize_contrast(
                        {**common, "contrast": "combined_minus_original_within_setting"},
                        matched,
                        metric,
                    )
                )
                if (eps, lr) != (0.005, 1.0):
                    change = {
                        seed: sign * (base[seed][metric] - reference[seed][metric]) for seed in base
                    }
                    contrasts.append(
                        summarize_contrast(
                            {**common, "contrast": "original_setting_minus_original_reference"},
                            change,
                            metric,
                        )
                    )
                    did = {
                        seed: matched[seed]
                        - sign * (reference_combined[seed][metric] - reference[seed][metric])
                        for seed in base
                    }
                    contrasts.append(
                        summarize_contrast(
                            {
                                **common,
                                "contrast": "intervention_benefit_setting_minus_reference_DID",
                            },
                            did,
                            metric,
                        )
                    )
    endpoint = [c for c in contrasts if c["metric"] in ("reward", "regret")]
    for c, p in zip(endpoint, holm_adjust([c["exact_sign_p"] for c in endpoint]), strict=True):
        c["holm_endpoint_p"] = p
    output.mkdir(parents=True)
    for name, values in (
        ("per_seed", per_seed),
        ("cell_means", means),
        ("paired_contrasts", contrasts),
        ("benchmark_means", benchmark_means),
        ("factorial_interactions", interactions),
    ):
        write_csv(output / f"{name}.csv", values)
    figures = []
    for index, key in enumerate(sorted(groups)):
        selected = [r for r in means if (r["experiment"], r["track"], r["environment"]) == key]
        settings = sorted({(r["epsilon"], r["learning_rate_multiplier"]) for r in selected})
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for method in ("original", "combined"):
            lookup = {
                (r["epsilon"], r["learning_rate_multiplier"]): r
                for r in selected
                if r["method"] == method
            }
            for ax, metric in zip(
                axes, ("regret", "model_saturation_fraction_unweighted"), strict=True
            ):
                values = [lookup[x][metric + "_mean"] for x in settings]
                sd = [lookup[x][metric + "_seed_sd"] or 0 for x in settings]
                ax.errorbar(
                    range(len(settings)), values, yerr=sd, marker="o", capsize=3, label=method
                )
                ax.set(
                    xticks=range(len(settings)),
                    xticklabels=[f"eps={e:g}\nLR x{lr:g}" for e, lr in settings],
                    ylabel=metric,
                )
                ax.legend()
        fig.suptitle(
            key[2]
            + " — exploratory sensitivity\nMean ± sample SD across paired seeds; not confidence intervals"
        )
        name = f"sensitivity_{index}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        figures.append(name)
    warnings += [
        "Exploratory follow-up designed after the first study; fresh seeds do not make the selected study design confirmatory.",
        "All four settings are reported. A configuration chosen from these results requires a separate locked evaluation cohort; it is not a confirmed best configuration.",
        "Every comparison is paired within environment and seed. Positive effects mean regret/saturation reduction or reward/throughput increase.",
        "DID is the combined-original benefit at a setting minus that benefit at epsilon=.005, LR multiplier=1; it is descriptive effect modification, not a separate mechanistic proof.",
        "The Holm family contains all final reward/regret matched, original-setting-change and DID contrasts; saturation/throughput contrasts are descriptive.",
        "Epsilon-by-learning-rate interactions are descriptive: signed endpoint(both changes)-endpoint(epsilon only)-endpoint(rate only)+endpoint(reference), separately for each algorithm; they are not additional adjusted discoveries.",
        "Bootstrap intervals are unadjusted paired-seed percentile intervals. Exact sign tests target sign balance, not the mean-effect null.",
        "Sparse saturation and regret decomposition describe each learner's own evolving bank; current greedy-action coverage gaps are not irreducible architecture error.",
        "Runtime includes online diagnostic/checkpoint overhead and is machine-specific. Unequal method cost remains part of the comparison.",
    ]
    result = dict(
        schema_version=1,
        evidence="exploratory_sensitivity_not_confirmation",
        n_runs=len(records),
        contrasts=contrasts,
        cell_means=means,
        benchmark_means=benchmark_means,
        factorial_interactions=interactions,
        endpoint_holm_family_size=len(endpoint),
        warnings=warnings,
        source_files=sources,
        script_sha256=sha256(Path(__file__)),
        imported_analyzer_sha256=sha256(Path(__file__).with_name("analyze_methodology_study.py")),
        figures=figures,
    )
    (output / "review.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Exploratory sensitivity review",
        "",
        f"Validated {len(records)} runs. This is a diagnostic follow-up, not confirmation of a chosen setting.",
        "",
        "## Matched original versus combined",
        "",
        "| Environment | Epsilon | LR multiplier | Regret reduction | Interval | Wins/ties/losses | Holm p |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for c in contrasts:
        if c["contrast"] == "combined_minus_original_within_setting" and c["metric"] == "regret":
            lines.append(
                f"| {c['environment']} | {c['epsilon']} | {c['learning_rate_multiplier']} | {c['mean_benefit']:.3f} | [{c['ci_low']}, {c['ci_high']}] | {c['wins']}/{c['ties']}/{c['losses']} | {c['holm_endpoint_p']} |"
            )
    lines += [
        "",
        "`paired_contrasts.csv` also reports changes to the original algorithm under each setting and differences-in-differences relative to the original setting. `per_seed.csv` retains each replicate; `cell_means.csv` includes saturation, prediction error, regret components, and compute.",
        "",
        "## Limits",
        "",
    ] + ["- " + w for w in warnings]
    lines += ["", "## Figures", ""] + [f"![{name}]({name})" for name in figures]
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.input, args.output)
    print(
        json.dumps(
            dict(
                n_runs=report["n_runs"],
                output=str(args.output.resolve()),
                evidence=report["evidence"],
            ),
            indent=2,
        )
    )

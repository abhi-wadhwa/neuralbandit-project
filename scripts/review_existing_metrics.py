"""Audit trusted local pilot artifacts without changing experiment source identities.

Run from repository root. Checkpoints are Python pickle: only use locally generated
trusted artifacts. This script never feeds evaluator diagnostics into a learner.
"""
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


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exact_sign_p(differences):
    """Two-sided sign test; ties removed, no normal approximation."""
    wins = sum(x > 0 for x in differences)
    losses = sum(x < 0 for x in differences)
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.


def entropy_stats(probabilities):
    p = np.asarray(probabilities)
    h = -np.sum(p * np.log(np.maximum(p, 1e-300)), axis=1)
    return h, np.exp(h), 1 / np.sum(p*p, axis=1), p.max(axis=1)


def review(inputs, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    records, validation_warnings, sources = discover_runs([Path(p) for p in inputs])
    per_seed, events, diagnostic_rows = [], [], []
    for rec in records:
        s = rec.summary
        key = group_key(s)
        common = dict(experiment=key[0], track=key[1], environment=key[2],
                      algorithm=s["algorithm"], seed=s["seed"], run_id=s["run_id"])
        checkpoint_path = rec.path / "checkpoint.pt"
        checkpoint = load_checkpoint(checkpoint_path)
        for field in ("config_hash", "code_hash", "data_hash"):
            if checkpoint[field] != s[field]:
                raise ValueError(f"Checkpoint identity mismatch: {rec.path}, {field}")
        if checkpoint["completed_rounds"] != s["horizon"]:
            raise ValueError(f"Checkpoint incomplete: {rec.path}")
        rewards, regrets = np.asarray(checkpoint["rewards"]), np.asarray(checkpoint["regrets"])
        for field, values in (("cumulative_reward", rewards), ("cumulative_regret", regrets)):
            if len(values) != s["horizon"] or not np.isfinite(values).all() or not np.isclose(values.sum(), s[field]):
                raise ValueError(f"Checkpoint counters disagree: {rec.path}, {field}")
        sources.append(dict(path=str(checkpoint_path.resolve()), sha256=sha256(checkpoint_path), kind="checkpoint"))
        changes = [e["round"] for e in s.get("change_events", [])]
        post_regret, post_rounds, excess = 0., 0, []
        for index, event in enumerate(s.get("change_events", [])):
            at = event["round"]
            end = min(at+5000, changes[index+1] if index+1 < len(changes) else s["horizon"])
            width = end-at
            value = float(regrets[at:end].sum())
            if width != event["post_change_window_rounds"] or not np.isclose(value, event["post_change_regret"]):
                raise ValueError(f"Change-window mismatch: {rec.path}")
            # Never mix the previous regime into the pre-change reference window.
            pre_start = max(changes[index-1] if index else 0, at-width)
            pre_rate = float(regrets[pre_start:at].mean()) if pre_start < at else None
            excess_rate = value/width-pre_rate if pre_rate is not None else None
            if excess_rate is not None:
                excess.append(excess_rate)
            post_regret += value
            post_rounds += width
            events.append({**common, "change_round": at, "post_window_rounds": width,
                           "pre_window_rounds": at-pre_start, "pre_regret_rate": pre_rate,
                           "post_regret": value, "post_regret_rate": value/width,
                           "post_minus_pre_regret_rate_descriptive": excess_rate,
                           "recovery_applicable": event.get("recovery_applicable", False),
                           "recovery_censored": event.get("recovery_censored", True),
                           "recovery_round": event.get("recovery_round")})
        eligible = [e for e in s.get("change_events", []) if e.get("recovery_applicable", False)]
        row = {**common, "horizon": s["horizon"], "reward": float(rewards.sum()),
               "reward_rate": float(rewards.mean()), "regret": float(regrets.sum()),
               "regret_rate": float(regrets.mean()), "regret_kind": s["regret_kind"],
               "post_change_regret": post_regret if changes else None,
               "post_change_rounds": post_rounds,
               "post_change_regret_rate": post_regret/post_rounds if post_rounds else None,
               "post_minus_pre_regret_rate_descriptive": float(np.mean(excess)) if excess else None,
               "recovery_eligible_events": len(eligible),
               "recovery_censored_events": sum(e.get("recovery_censored", True) for e in eligible),
               "elapsed_seconds": s["elapsed_seconds"], "rounds_per_second": s["rounds_per_second"],
               "full_trace_rounds": len(checkpoint.get("traces", []))}
        file = rec.path / "diagnostics.npz"
        if file.exists():
            sources.append(dict(path=str(file.resolve()), sha256=sha256(file), kind="diagnostics"))
            with np.load(file, allow_pickle=False) as data:
                if "model_probabilities" in data:
                    probabilities, rounds = data["model_probabilities"], data["rounds"]
                    if probabilities.ndim != 2 or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
                        raise ValueError(f"Invalid probabilities: {file}")
                    h, effective, inverse_simpson, maximum = entropy_stats(probabilities)
                    if len(rounds) != len(probabilities):
                        raise ValueError(f"Mismatched diagnostic lengths: {file}")
                    scores = data["greedy_expected_rewards"] if "greedy_expected_rewards" in data else None
                    if scores is not None and (scores.shape != probabilities.shape or not np.isfinite(scores).all()):
                        raise ValueError(f"Invalid scores: {file}")
                    gaps = []
                    for i, at in enumerate(rounds):
                        d = {**common, "round_zero_based_pre_update": int(at), "entropy": float(h[i]),
                             "effective_models_exp_entropy": float(effective[i]),
                             "effective_models_inverse_simpson": float(inverse_simpson[i]),
                             "max_model_probability": float(maximum[i])}
                        if scores is not None:
                            gap = float(scores[i].max()-np.dot(probabilities[i], scores[i]))
                            gaps.append(gap)
                            d.update(bank_best_greedy_score=float(scores[i].max()),
                                     bank_weighted_greedy_score=float(np.dot(probabilities[i], scores[i])),
                                     bank_greedy_score_gap=gap,
                                     score_std_across_models=float(scores[i].std()),
                                     score_range_across_models=float(np.ptp(scores[i])))
                        diagnostic_rows.append(d)
                    row.update(diagnostic_samples=len(rounds), entropy_sample_mean=float(h.mean()),
                               effective_models_sample_mean=float(effective.mean()),
                               max_model_probability_sample_mean=float(maximum.mean()),
                               bank_greedy_score_gap_sample_mean=float(np.mean(gaps)) if gaps else None)
        per_seed.append(row)

    groups = defaultdict(list)
    for row in per_seed:
        groups[(row["experiment"], row["track"], row["environment"])].append(row)
    comparisons, method_summaries = [], []
    for key, rows in sorted(groups.items()):
        methods = defaultdict(dict)
        for row in rows:
            methods[row["algorithm"]][row["seed"]] = row
        for method, seeds in sorted(methods.items()):
            values = list(seeds.values())
            rewards = np.array([r["reward_rate"] for r in values])
            worst = min(values, key=lambda x: x["reward_rate"])
            method_summaries.append(dict(experiment=key[0], track=key[1], environment=key[2], algorithm=method,
                n_seeds=len(values), reward_rate_mean=float(rewards.mean()),
                reward_rate_seed_sd=float(rewards.std(ddof=1)) if len(values)>1 else None,
                worst_observed_seed=worst["seed"], worst_observed_reward_rate=float(rewards.min()),
                best_observed_reward_rate=float(rewards.max()),
                highest_observed_regret_rate=max(r["regret_rate"] for r in values),
                median_rounds_per_second=float(np.median([r["rounds_per_second"] for r in values])),
                effective_models_sample_mean=float(np.mean([r["effective_models_sample_mean"] for r in values]))
                    if all("effective_models_sample_mean" in r for r in values) else None,
                bank_greedy_score_gap_sample_mean=float(np.mean([r["bank_greedy_score_gap_sample_mean"] for r in values]))
                    if all(r.get("bank_greedy_score_gap_sample_mean") is not None for r in values) else None))
        for baseline in ("nb2_original", "nb2_uniform"):
            if baseline not in methods:
                continue
            for method, candidate in sorted(methods.items()):
                if method == baseline:
                    continue
                base = methods[baseline]
                if set(base) != set(candidate):
                    raise ValueError("Paired seeds differ")
                for metric in ("reward", "reward_rate", "regret", "regret_rate", "post_change_regret_rate"):
                    if any(r.get(metric) is None for r in [*base.values(), *candidate.values()]):
                        continue
                    stats = paired_bootstrap({k:v[metric] for k,v in base.items()}, {k:v[metric] for k,v in candidate.items()})
                    diff = np.array(stats["differences"])
                    benefit = diff if metric.startswith("reward") else -diff
                    ci = stats["confidence_interval"] or (None,None)
                    comparisons.append(dict(experiment=key[0], track=key[1], environment=key[2],
                        baseline=baseline, candidate=method, metric=metric, difference_direction="candidate minus baseline",
                        favorable_direction="positive" if metric.startswith("reward") else "negative", n_pairs=len(diff),
                        mean_difference=float(diff.mean()), median_difference=float(np.median(diff)),
                        difference_seed_sd=float(diff.std(ddof=1)) if len(diff)>1 else None,
                        minimum_difference=float(diff.min()), maximum_difference=float(diff.max()),
                        wins=int((benefit>0).sum()), ties=int((benefit==0).sum()), losses=int((benefit<0).sum()),
                        win_fraction=float((benefit>0).mean()), exploratory_bootstrap_low=ci[0],
                        exploratory_bootstrap_high=ci[1], exact_sign_p_two_sided=exact_sign_p(diff),
                        seeds=";".join(map(str,stats["seeds"])),
                        differences=";".join(map(str,stats["differences"]))))

    output.mkdir(parents=True)
    for name, values in (("per_seed",per_seed),("comparisons",comparisons),("method_summaries",method_summaries),
                         ("change_events",events),("sparse_diagnostics",diagnostic_rows)):
        write_csv(output/f"{name}.csv", values)
    fig, ax = plt.subplots(figsize=(10,6), layout="constrained")
    selected = [c for c in comparisons if c["baseline"]=="nb2_original" and c["candidate"]=="nb2_discounted" and c["metric"]=="reward_rate"]
    for i,c in enumerate(selected):
        x = np.array([float(v) for v in c["differences"].split(";")])*100
        ax.scatter(x,np.full(len(x),i),s=30,alpha=.75)
        ax.scatter(c["mean_difference"]*100,i,marker="D",s=50,color="black")
    ax.axvline(0,color="grey",linestyle="--")
    ax.set(yticks=range(len(selected)),yticklabels=[c["experiment"]+" / "+c["environment"] for c in selected],
           xlabel="Discounted minus original reward rate (percentage points)",
           title="Observed paired-seed effects; black diamond = mean\nSmall pilots, inspected seeds, exploratory evidence")
    fig.savefig(output/"paired_seed_effects.png",dpi=160)
    plt.close(fig)
    diagnostic_groups = [r for r in method_summaries if r["experiment"] == "pipeline_evaluation_only"]
    if diagnostic_groups:
        labels = sorted({r["environment"] for r in diagnostic_groups})
        fig, ax = plt.subplots(figsize=(10,5), layout="constrained")
        for method in sorted({r["algorithm"] for r in diagnostic_groups}):
            values = {r["environment"]:r["effective_models_sample_mean"] for r in diagnostic_groups if r["algorithm"] == method}
            ax.plot(range(len(labels)), [values.get(label) for label in labels], marker="o", label=method)
        ax.set(xticks=range(len(labels)), xticklabels=[x.removeprefix("synthetic_") for x in labels],
               ylabel="Effective models exp(entropy), sample mean", ylim=(0,16),
               title="Sparse selector concentration along each learner's trajectory\nThree seeds; equal sample weighting, not a causal mechanism test")
        ax.legend()
        fig.savefig(output/"selector_effective_models.png",dpi=160)
        plt.close(fig)
    warnings = validation_warnings + [
        "Seeds 100..102 have already been inspected; subsequent method design requires fresh locked evaluation seeds.",
        "Two/three seed percentile-bootstrap intervals are discrete and weak; exclusion of zero is not confirmatory evidence.",
        "Exact sign tests and all comparisons are exploratory, with no multiplicity-adjusted discovery claim.",
        "Worst observed seed is a sample minimum, not a robust tail-risk or population-quantile estimate.",
        "Post-minus-pre regret differences confound adaptation and regime difficulty; use paired post-change comparisons for method contrasts.",
        "Recovery is only defined for eligible equal-difficulty changes; inapplicable is not censored failure.",
        "Sparse diagnostic averages weight samples equally, not elapsed rounds. Scores concern one context at each sample.",
        "metrics.csv selector_entropy may be one logging interval stale; this audit uses explicitly timestamped diagnostics.npz arrays instead.",
        "Bank greedy-score gap ignores action exploration and counterfactual network learning; it is not policy regret or causal selector benefit.",
        "Actual model-action disagreement, predictive uncertainty calibration, and IPS/DR policy evaluation are unavailable in these default logs.",
        "Runtime includes measured online execution/logging/checkpoint costs and depends on machine contention; initialization/data-load costs are excluded.",
    ]
    result = dict(schema_version=1,n_runs=len(records),evidence="exploratory_existing_pilots",
                  statistical_unit="paired whole seed",warnings=warnings,source_files=sources,
                  script_sha256=sha256(Path(__file__)),comparisons=comparisons,method_summaries=method_summaries)
    (output/"review.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    artifacts = {p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output/"integrity.json").write_text(json.dumps(dict(artifacts=artifacts,source_files=sources),indent=2)+"\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,action="append")
    parser.add_argument("--output",type=Path,default=Path("artifacts/methodology_review"))
    args = parser.parse_args()
    inputs = args.input or [Path("runs/final")/name for name in ("pilot","covtype_pilot","pipeline_evaluation")]
    result = review(inputs,args.output)
    print(json.dumps(dict(n_runs=result["n_runs"],output=str(args.output.resolve()),warnings=result["warnings"]),indent=2))


if __name__ == "__main__":
    main()

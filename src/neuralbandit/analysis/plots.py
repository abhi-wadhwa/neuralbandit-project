"""Noninteractive, directly traceable figures from validated run records."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .aggregate import RunRecord, group_key


def make_plots(records: list[RunRecord], output: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    paths = []
    for record in records:
        groups[group_key(record.summary)].append(record)
    for key, group in sorted(groups.items()):
        stem = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
        methods = defaultdict(list)
        for rec in group:
            methods[rec.summary["algorithm"]].append(rec)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for method, reps in sorted(methods.items()):
            common = sorted(set.intersection(*({r["round"] for r in rec.metrics} for rec in reps)))
            if not common:
                continue
            for ax, field in zip(axes, ("cumulative_reward", "cumulative_regret"), strict=True):
                lookup = [{r["round"]: r[field] for r in rec.metrics} for rec in reps]
                vals = np.array([[rows[t] for t in common] for rows in lookup])
                mean = vals.mean(axis=0)
                (line,) = ax.plot(common, mean, label=f"{method} (n={len(reps)})", linewidth=1.4)
                if len(reps) > 1:
                    sd = vals.std(axis=0, ddof=1)
                    ax.fill_between(
                        common, mean - sd, mean + sd, alpha=0.13, color=line.get_color()
                    )
        axes[0].set(ylabel="Cumulative reward", xlabel="Completed rounds")
        axes[1].set(
            ylabel=f"Cumulative regret ({group[0].summary['regret_kind']})",
            xlabel="Completed rounds",
        )
        for ax in axes:
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=8, loc="best")
        fig.suptitle(
            f"{' / '.join(key)}\nMean across seeds; shading is ±1 sample SD, not a confidence interval",
            fontsize=11,
        )
        name = f"curves_{stem}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        paths.append(name)

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for method, reps in sorted(methods.items()):
            x = np.mean([r.summary["elapsed_seconds"] for r in reps])
            y = np.mean([r.summary["cumulative_reward"] / r.summary["horizon"] for r in reps])
            ax.scatter([x], [y], s=35, label=method)
        ax.set(
            xlabel="Mean elapsed seconds per run",
            ylabel="Mean reward per round",
            title=f"Compute and reward: {' / '.join(key)}",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="best")
        name = f"compute_{stem}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        paths.append(name)

        # One representative seed per algorithm, selected by the smallest seed
        # rather than by performance. Every diagnostic plot states its seed.
        for method, reps in sorted(methods.items()):
            rec = min(reps, key=lambda r: r.summary["seed"])
            file = rec.path / "diagnostics.npz"
            if not file.exists():
                continue
            with np.load(file, allow_pickle=False) as data:
                if "rounds" not in data or "model_probabilities" not in data:
                    continue
                rounds = np.asarray(data["rounds"])
                probs = np.asarray(data["model_probabilities"])
                if probs.ndim != 2 or len(rounds) != len(probs) or probs.shape[1] == 0:
                    continue
                fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
                ax.plot(rounds, probs, linewidth=0.9, alpha=0.8)
                for event in rec.summary.get("change_events", []):
                    ax.axvline(
                        event["round"], color="black", linestyle="--", alpha=0.3, linewidth=0.7
                    )
                ax.set(
                    xlabel="Zero-based round index (pre-update)",
                    ylabel="Model selection probability",
                    ylim=(0, 1),
                    title=f"{method}, seed {rec.summary['seed']}\n{' / '.join(key)}; dashed markers are evaluator-only changes",
                )
                name = f"selector_{stem}_{hashlib.sha256(method.encode()).hexdigest()[:8]}.png"
                fig.savefig(output / name, dpi=160)
                plt.close(fig)
                paths.append(name)
                if "greedy_expected_rewards" in data:
                    scores = np.asarray(data["greedy_expected_rewards"])
                    if scores.ndim == 2 and scores.shape[0] == len(rounds):
                        fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
                        ax.plot(rounds, scores, linewidth=0.8, alpha=0.65)
                        ax.set(
                            xlabel="Zero-based round index (pre-update)",
                            ylabel="Expected reward of current greedy actions",
                            title=f"Current-bank diagnostic: {method}, seed {rec.summary['seed']}\nNot counterfactual standalone expert learning trajectories",
                        )
                        name = f"network_scores_{stem}_{hashlib.sha256(method.encode()).hexdigest()[:8]}.png"
                        fig.savefig(output / name, dpi=160)
                        plt.close(fig)
                        paths.append(name)
    return paths

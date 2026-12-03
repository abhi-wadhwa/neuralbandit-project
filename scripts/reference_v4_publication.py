"""Publication assets gated on complete independently verified reference evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "artifacts/reference_v4_independent_validation.json"
ANALYSIS = ROOT / "artifacts/reference_v4_analysis"
LABELS = {
    "nb2_original": "NB2",
    "nb3": "NB3",
    "linucb": "LinUCB",
    "linear_cts": "CTS",
    "banditron": "Banditron",
}
ENVIRONMENTS = ["covtype_stationary", "covtype_abrupt"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def status():
    if not GATE.exists():
        return {
            "status": "pending_independent_100_run_gate",
            "publication_ready": False,
            "figure_generated": False,
        }
    gate = json.loads(GATE.read_text())
    ready = (
        gate.get("status") == "passed"
        and gate.get("publication_gate_passed") is True
        and gate.get("completed_runs") == 100
    )
    return {
        "status": "gate_present_revalidation_required" if ready else "incomplete_gate",
        "publication_ready": ready,
        "figure_generated": False,
    }


def verified_gate():
    require(
        GATE.exists(), "No independent100-run validation receipt; cannot publish partial curves"
    )
    gate = json.loads(GATE.read_text())
    require(
        gate.get("status") == "passed"
        and gate.get("publication_gate_passed") is True
        and gate.get("completed_runs") == gate.get("planned_runs") == 100
        and gate.get("planned_rounds") == 250000000,
        "Reference publication gate is incomplete",
    )
    require(
        gate.get("analysis_checks", {}).get("paired_contrasts_checked") == 16,
        "Independent analysis checks missing",
    )
    # Bind the receipt to its exact evidence, not only its success label.
    for relative, expected in gate["input_sha256"].items():
        require(digest(ROOT / relative) == expected, f"Stale independent gate input: {relative}")
    return gate


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def publish(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    require(not output.exists(), "Use a new publication output directory")
    gate = verified_gate()
    curve_path = ANALYSIS / "curve_data.csv"
    means_path = ANALYSIS / "method_means.csv"
    curve_rows = rows(curve_path)
    groups = defaultdict(list)
    for row in curve_rows:
        groups[row["environment"], row["method"], int(row["seed"])].append(row)
    expected_groups = {(e, m, s) for e in ENVIRONMENTS for m in LABELS for s in range(200, 210)}
    require(set(groups) == expected_groups, "Incomplete reference curve matrix")
    grid = np.arange(10000, 2500001, 10000)
    matrices = {}
    for env in ENVIRONMENTS:
        for method in LABELS:
            per_seed = []
            for seed in range(200, 210):
                selected = sorted(groups[env, method, seed], key=lambda r: int(r["round"]))
                require(
                    np.array_equal([int(r["round"]) for r in selected], grid),
                    "Incomplete or duplicate curve time grid",
                )
                values = np.array([float(r["cumulative_mistakes"]) for r in selected])
                require(
                    np.isfinite(values).all()
                    and np.all(np.diff(values) >= 0)
                    and np.all((values >= 0) & (values <= grid)),
                    "Invalid cumulative mistakes",
                )
                per_seed.append(np.r_[0.0, values])
            matrices[env, method] = np.array(per_seed)
    means = {(r["environment"], r["method"]): r for r in rows(means_path)}
    require(
        set(means) == {(e, m) for e in ENVIRONMENTS for m in LABELS},
        "Incomplete reference accuracy table",
    )
    output.mkdir(parents=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 2.7), constrained_layout=True)
    x = np.r_[0, grid] / 1e6
    colors = {
        "nb2_original": "#0072B2",
        "nb3": "#D55E00",
        "linucb": "#009E73",
        "linear_cts": "#CC79A7",
        "banditron": "#7F7F7F",
    }
    for ax, env in zip(axes, ENVIRONMENTS, strict=True):
        for method in LABELS:
            values = matrices[env, method] / 1e6
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(x, mean, label=LABELS[method], color=colors[method], lw=1.4)
            ax.fill_between(x, mean - sd, mean + sd, color=colors[method], alpha=0.12, lw=0)
        ax.plot(x, (6 / 7) * x, "--", color="#222222", lw=1.2, label="Uniform (analytic)")
        ax.set(
            title="(a) Stationary" if env == ENVIRONMENTS[0] else "(b) Circular label drift",
            xlabel="Rounds (millions)",
            ylabel="Cumulative mistakes (millions)",
            xlim=(0, 2.5),
        )
        ax.grid(alpha=0.15)
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    figure.savefig(output / "reference_mistake_curves.pdf")
    figure.savefig(output / "reference_mistake_curves.png", dpi=220)
    plt.close(figure)
    table, tex_rows = [], []
    for method, label in LABELS.items():
        stationary, drift = means[ENVIRONMENTS[0], method], means[ENVIRONMENTS[1], method]
        source = 100 * float(stationary["source_last_100k_accuracy"])
        observed = 100 * float(stationary["last_100k_accuracy_mean"])
        sd = 100 * float(stationary["last_100k_accuracy_sd"])
        drift_mean = 100 * float(drift["last_100k_accuracy_mean"])
        drift_sd = 100 * float(drift["last_100k_accuracy_sd"])
        table.append(
            {
                "method": label,
                "source_stationary_accuracy_percent": source,
                "reproduced_stationary_accuracy_percent": observed,
                "stationary_seed_sd_percentage_points": sd,
                "stationary_difference_percentage_points": observed - source,
                "reproduced_drift_accuracy_percent": drift_mean,
                "drift_seed_sd_percentage_points": drift_sd,
            }
        )
        tex_rows.append(
            f"{label} & {source:.0f} & ${observed:.2f}\\pm{sd:.2f}$ & {observed - source:+.2f} & ${drift_mean:.2f}\\pm{drift_sd:.2f}$ \\"
        )
    # Explicitly terminate each row with two LaTeX backslashes.
    tex_rows = [r.rstrip("\\") + "\\\\" for r in tex_rows]
    with (output / "source_accuracy_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (output / "source_accuracy_rows.tex").write_text("\n".join(tex_rows) + "\n", encoding="utf-8")
    figure_caption = "Full reference reproduction attempt: ten seeds per learned method and condition, 2.5 million rounds. Solid lines show mean cumulative perfect-label mistakes; bands show plus/minus one sample standard deviation across seeds, not confidence intervals. The dashed uniform-action curve is the analytic expectation (6/7)t, with no measured variance band. These mistakes are not the original offline-classifier regret; the original classifier predictions are unavailable. The horizon is inferred from the source figure. Completion does not imply agreement with the source ranking."
    table_caption = "Accuracy over the final 100,000 predictions, in percent. Reproduced entries are mean plus/minus sample standard deviation over ten seeds. Source stationary values are rounded percentages from the original paper; the difference column is reproduced minus source, in percentage points. No numerical source drift accuracy is supplied."
    (output / "captions.txt").write_text(
        "FIGURE\n" + figure_caption + "\n\nTABLE\n" + table_caption + "\n", encoding="utf-8"
    )
    inputs = {
        "artifacts/reference_v4_independent_validation.json": digest(GATE),
        "artifacts/reference_v4_analysis/curve_data.csv": digest(curve_path),
        "artifacts/reference_v4_analysis/method_means.csv": digest(means_path),
        "scripts/reference_v4_publication.py": digest(__file__),
    }
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "complete_reference_publication_assets",
        "scope": "Typesetting/extraction only; no new learners or experimental selection",
        "completed_runs": 100,
        "rounds": 250000000,
        "scientific_source_hash": gate["scientific_source_hash"],
        "inputs_sha256": inputs,
        "outputs_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
        "figure_caption": figure_caption,
        "table_caption": table_caption,
        "analytic_baseline": {
            "action_probability": 1 / 7,
            "expected_mistakes_per_round": 6 / 7,
            "variance_band": False,
        },
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "output": str(output)}))


def balance_plan():
    destination = ROOT / "artifacts/reference_v4_class_balance_plan.json"
    require(not destination.exists(), "Exploratory class-balance plan already exists")
    plan = {
        "declared_at_utc": datetime.now(UTC).isoformat(),
        "status": "exploratory_plan_before_class_specific_outcomes",
        "timing": "Declared after reference execution began and partial aggregate rewards existed, but before computing or inspecting class-specific recall. This is not original preregistration.",
        "scope": "Class-imbalance diagnosis only; outside every frozen primary/secondary inferential family",
        "cohort": "All100 reference runs, after independent final publication gate passes",
        "window": "Final100000 rounds only, matching the source-comparison accuracy window",
        "labels": "Observed true action class0..6 after any circular relabeling. The final100000 window is inside the last regime, so relabeling is a fixed permutation and macro-recall also equals canonical-cover-class macro-recall.",
        "metrics": [
            "Per-class support count",
            "Per-class recall: sum(correctness reward for true class c)/number of true-class-c rounds",
            "Macro recall: arithmetic mean of all seven class recalls",
            "Micro accuracy: total correctness rewards/100000; must equal existing final-window accuracy",
        ],
        "aggregation": "Equal-weight mean and sample SD over the ten paired seeds for each method/environment. Descriptive results only; no p-values or new primary endpoint.",
        "zero_support": "Report macro recall as unavailable if any of seven classes has zero support; never silently omit classes or change the window",
        "reconstruction": "Use checksummed cached zero-based labels; regenerate the recorded NumPy SeedSequence([shuffle_seed,202]) permutation and verify its full stream_indices_sha256; apply recorded start_offset, fixed wraparound, and searchsorted(change_rounds,t,side=right) circular shift. Contexts and neural learners need not be reconstructed.",
        "checks_before_analysis": [
            "Raw dataset and label-array checksums",
            "Exact stream permutation checksum",
            "Recorded source/manifest identity",
            "Compare reconstructed labels with the unchanged source environment's label pathway at random positions, wrap boundaries and drift boundaries, without invoking learners",
        ],
        "no_selection": "Report all methods and all seven classes. Do not tune a model, choose a favorable window, replace micro accuracy, or use this diagnostic to label an exploratory gain confirmatory.",
        "reference_plan_sha256": digest(ROOT / "artifacts/reference_v4_plan.json"),
        "reference_config_sha256": digest(ROOT / "configs/reference_v4.yaml"),
        "publication_script_sha256": digest(__file__),
    }
    write_json(destination, plan)
    print(json.dumps({"status": plan["status"], "path": str(destination)}))


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--freeze-balance-plan", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/reference_v4_publication")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status()))
    elif args.freeze_balance_plan:
        balance_plan()
    else:
        publish(args.output)


if __name__ == "__main__":
    main()

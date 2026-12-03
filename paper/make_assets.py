"""Build publication assets from completed evidence; never run or tune a learner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neuralbandit.checkpoint import load_checkpoint

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument(
    "--analysis-root", type=Path, help="Directory containing the artifact subdirectories"
)
parser.add_argument(
    "--run-root", type=Path, help="Directory containing confirmation run-ID directories"
)
parser.add_argument(
    "--confirmation-analysis", type=Path, help="Override confirmation table directory"
)
parser.add_argument(
    "--development-analysis", type=Path, help="Override development table directory"
)
parser.add_argument(
    "--output-paper", type=Path, help="Destination for generated tables and figures"
)
args = parser.parse_args()
ROOT = args.root.resolve()
ANALYSES = (args.analysis_root or ROOT / "artifacts").resolve()
CONFIRMATION = (args.confirmation_analysis or ANALYSES / "confirmation_v3_analysis").resolve()
DEVELOPMENT = (args.development_analysis or ANALYSES / "development_v3_analysis").resolve()
RUNS = (args.run_root or ROOT / "runs/confirmation_v3").resolve()
PAPER = (args.output_paper or ROOT / "paper").resolve()
PAPER.mkdir(parents=True, exist_ok=True)
TABLES = PAPER / "generated"
FIGURES = PAPER / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
inputs = {}


def register(path):
    path = Path(path).resolve()
    for prefix, base in [
        ("", ROOT),
        ("analysis/", ANALYSES),
        ("confirmation_runs/", RUNS),
        ("confirmation_analysis/", CONFIRMATION),
        ("development_analysis/", DEVELOPMENT),
    ]:
        if path.is_relative_to(base):
            key = prefix + path.relative_to(base).as_posix()
            break
    else:
        raise ValueError(f"Input is outside declared roots: {path}")
    inputs[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def rows(relative):
    path = ANALYSES / relative.removeprefix("artifacts/")
    if relative.startswith("artifacts/confirmation_v3_analysis/"):
        path = CONFIRMATION / Path(relative).name
    elif relative.startswith("artifacts/development_v3_analysis/"):
        path = DEVELOPMENT / Path(relative).name
    with register(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, lines):
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def fmt(value, places=2):
    return f"{float(value):,.{places}f}"


labels = {
    "v2_marginal": r"M-IPS (anchor)",
    "normalized_mse": r"N-IPS (scale control)",
    "unweighted_mse": r"UNW (selected)",
    "linucb": r"LinUCB",
}
envs = ["synthetic_irregular", "synthetic_stationary"]
final = rows("artifacts/confirmation_v3_analysis/method_means.csv")
means = {(r["environment"], r["algorithm"]): r for r in final}
pairs = rows("artifacts/confirmation_v3_analysis/paired_comparisons.csv")
paired = {(r["environment"], r["baseline"], r["candidate"], r["metric"]): r for r in pairs}

lines = []
for label in labels:
    parts = [labels[label]]
    for env in envs:
        r = means[env, label]
        value = fmt(r["regret_mean"])
        if label == "unweighted_mse":
            value = r"\mathbf{" + value + "}"
        parts.append("$" + value + r"\,\pm\," + fmt(r["regret_seed_sd"]) + "$")
    parts += [fmt(means[e, label]["elapsed_seconds_mean"]) for e in envs]
    lines.append(" & ".join(parts) + r" \\")
write("confirmation_rows.tex", lines)

lines = []
for env, name in zip(envs, ["Irregular", "Stationary"], strict=True):
    r = paired[env, "v2_marginal", "unweighted_mse", "regret"]
    pct = 100 * float(r["mean_benefit"]) / float(means[env, "v2_marginal"]["regret_mean"])
    p_value = float(r["exact_sign_p"] if r["primary"] == "True" else r["holm_secondary_p"])
    mantissa, exponent = f"{p_value:.2e}".split("e")
    p = rf"${mantissa}\!\times\!10^{{{int(exponent)}}}$"
    lines.append(
        " & ".join(
            [
                name,
                fmt(r["mean_benefit"]),
                fmt(pct) + r"\%",
                "[" + fmt(r["ci_low"]) + ", " + fmt(r["ci_high"]) + "]",
                r["wins"] + "/" + r["n_pairs"],
                p,
            ]
        )
        + r" \\"
    )
write("paired_rows.tex", lines)

dev = rows("artifacts/development_v3_analysis/method_means.csv")
dev = {(r["environment"], r["algorithm"]): r for r in dev}
lines = []
for weight, prefix in [("N-IPS", "normalized"), ("UNW", "unweighted")]:
    for loss in ["mse", "bce"]:
        for bias in [False, True]:
            label = prefix + "_" + loss + ("_hidden" if bias else "")
            lines.append(
                " & ".join(
                    [
                        weight,
                        "MSE" if loss == "mse" else "BCE/4",
                        "Yes" if bias else "No",
                        *[fmt(dev[e, label]["regret_mean"], 1) for e in envs],
                    ]
                )
                + r" \\"
            )
write("development_rows.tex", lines)

lines = []
for label in ["v2_marginal", "normalized_mse", "unweighted_mse"]:
    r = means["synthetic_irregular", label]
    lines.append(
        " & ".join(
            [
                labels[label].split(" (")[0],
                fmt(100 * float(r["model_saturation_fraction_weighted_mean"])),
                fmt(r["model_brier_excess_weighted_mean"], 4),
                fmt(r["step_l2_mean_across_models_mean"], 4),
                fmt(r["step_l2_maximum_mean"], 3),
            ]
        )
        + r" \\"
    )
write("diagnostic_rows.tex", lines)

old = rows("artifacts/confirmation_v2_analysis/per_seed.csv")
lines = []
for label, name in [
    ("nb2_original", "Conditional NB2"),
    ("nb2_marginal", "Marginal IPS"),
    ("nb2_marginal_shared", "Marginal + shared"),
    ("linucb", "LinUCB"),
]:
    values = [
        np.mean(
            [float(r["regret"]) for r in old if r["environment"] == e and r["algorithm"] == label]
        )
        for e in envs
    ]
    lines.append(" & ".join([name, *[fmt(v, 1) for v in values]]) + r" \\")
write("earlier_rows.tex", lines)

replay = rows("artifacts/v3_replay_analysis/all_models.csv")
budget = rows("artifacts/v3_replay_budget/metrics.csv")
lines = []
for cell, model, name in [
    ("hb0_mse_none", "width25_lr0.01", "UNW, one pass"),
    ("hb0_mse_normalized_ips", "width25_lr0.01", "N-IPS, one pass"),
    ("hb0_bce_none", "width25_lr0.01", "UNW + BCE/4, one pass"),
    ("hb1_mse_none", "width25_lr0.01", "UNW + hidden bias, one pass"),
    ("replay", "", "UNW, ten passes"),
    ("ridge_same_log", "ridge", "Ridge, same observations"),
]:
    vals = []
    for policy in ["uniform", "context_biased"]:
        if cell == "replay":
            value = np.mean(
                [
                    float(r["greedy_policy_regret"])
                    for r in budget
                    if r["policy"] == policy and r["epoch"] == "10"
                ]
            )
        else:
            selected = [
                r
                for r in replay
                if r["policy"] == policy and r["cell"] == cell and r["model"] == model
            ]
            assert len(selected) == 1, (cell, model)
            value = float(selected[0]["greedy_policy_regret_mean"])
        vals.append(fmt(value, 4))
    lines.append(" & ".join([name, *vals]) + r" \\")
write("replay_rows.tex", lines)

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
colors = {
    "v2_marginal": "#C44E52",
    "normalized_mse": "#E69F00",
    "unweighted_mse": "#009E73",
    "linucb": "#0072B2",
}
styles = {"v2_marginal": "-", "normalized_mse": "--", "unweighted_mse": "-", "linucb": "-."}
perseed = rows("artifacts/confirmation_v3_analysis/per_seed.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), layout="constrained")
curve_rows = []
for ax, env, title in zip(axes, envs, ["(a) Irregular drift", "(b) Stationary"], strict=True):
    for label in labels:
        replicates = []
        for r in perseed:
            if r["environment"] != env or r["algorithm"] != label:
                continue
            cp = load_checkpoint(register(RUNS / r["run_id"] / "checkpoint.pt"))
            indices = np.r_[0, np.arange(99, 20000, 100)]
            y = np.cumsum(cp["regrets"])[indices]
            replicates.append(y)
        y = np.array(replicates)
        x = indices + 1
        ax.plot(
            x / 1000,
            y.mean(0) / 1000,
            label=labels[label].split(" (")[0],
            color=colors[label],
            linestyle=styles[label],
            lw=1.6,
        )
        ax.fill_between(
            x / 1000,
            (y.mean(0) - y.std(0, ddof=1)) / 1000,
            (y.mean(0) + y.std(0, ddof=1)) / 1000,
            color=colors[label],
            alpha=0.10,
            lw=0,
        )
        curve_rows += [
            dict(environment=env, algorithm=label, round=int(t), mean=float(m), sd=float(s))
            for t, m, s in zip(x, y.mean(0), y.std(0, ddof=1), strict=True)
        ]
    ax.set(title=title, xlabel="Rounds (thousands)", ylabel="Cumulative regret (thousands)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 4.4)
    ax.grid(alpha=0.15)
axes[0].legend(loc="upper left", frameon=False, ncol=2)
fig.savefig(FIGURES / "confirmation_curves.pdf")
fig.savefig(FIGURES / "confirmation_curves.png", dpi=220)
plt.close(fig)
with (TABLES / "curve_data.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(curve_rows[0]))
    writer.writeheader()
    writer.writerows(curve_rows)

source = json.loads(register(ANALYSES / "v3_confirmation_plan.json").read_text())
receipt = {
    "scientific_source_hash": source["code_hash"],
    "inputs": inputs,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "scope": "Typesetting and figure/table extraction only; no new experiments",
}
(PAPER / "asset_manifest.json").write_text(
    json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
)
print(f"Generated six tables and paired learning curves from {len(inputs)} recorded inputs.")

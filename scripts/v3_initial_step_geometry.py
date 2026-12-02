"""Initialization-only logit sensitivity probe. No rewards or study results are read."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from neuralbandit.agents import build_agent
from neuralbandit.config import resolve_configs
from neuralbandit.rng import derive_seed
from neuralbandit.runner import code_identity

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    config_path = ROOT / "configs/development_v3.yaml"
    output = ROOT / "artifacts/v3_initial_step_geometry"
    if output.exists():
        raise FileExistsError("choose a new artifact version; preserve existing diagnostics")
    configs = [
        c
        for c in resolve_configs(config_path)
        if c["agent"]["label"] == "normalized_mse"
        and c["environment"]["label"] == "synthetic_stationary"
    ]
    rows = []
    for config in configs:
        seed = config["seeds"][0]
        d, k = config["environment"]["context_dim"], config["environment"]["num_actions"]
        bank = build_agent(config["agent"], d, k, derive_seed(seed, "agent")).committee
        x = np.random.default_rng(np.random.SeedSequence([seed, 99901])).uniform(-1, 1, (512, d))
        x_norm_sq = np.sum(x * x, axis=1)
        for group in bank.groups:
            h = expit(np.einsum("nd,mkdh->nmkh", x, group["w1"], optimize=False))
            z = np.einsum("nmkh,mkh->nmk", h, group["w2"], optimize=False)
            s = expit(z)
            output_part = np.sum(h * h, axis=-1)
            hidden_delta = group["w2"][None] * h * (1 - h)
            hidden_bias_part = np.sum(hidden_delta**2, axis=-1)
            hidden_weight_part = x_norm_sq[:, None, None] * hidden_bias_part
            for enabled in (False, True):
                jacobian_sq = output_part + hidden_weight_part + enabled * hidden_bias_part
                for index, rate in enumerate(group["rates"]):
                    # Per unit prediction error and per unit update weight.
                    mse_response = rate * s[:, index] * (1 - s[:, index]) * jacobian_sq[:, index]
                    bce_response = rate * 0.25 * jacobian_sq[:, index]
                    rows.append(
                        {
                            "seed": seed,
                            "width": group["width"],
                            "learning_rate": float(rate),
                            "hidden_bias": enabled,
                            "probe_contexts": len(x),
                            "actions": k,
                            "mean_logit_jacobian_squared_norm": float(jacobian_sq[:, index].mean()),
                            "p90_logit_jacobian_squared_norm": float(
                                np.quantile(jacobian_sq[:, index], 0.9)
                            ),
                            "mean_output_weight_component": float(output_part[:, index].mean()),
                            "mean_hidden_weight_component": float(
                                hidden_weight_part[:, index].mean()
                            ),
                            "mean_enabled_hidden_bias_component": float(
                                enabled * hidden_bias_part[:, index].mean()
                            ),
                            "initial_logit_rms": float(np.sqrt(np.mean(z[:, index] ** 2))),
                            "initial_probability_extreme_01_fraction": float(
                                np.mean((s[:, index] < 0.01) | (s[:, index] > 0.99))
                            ),
                            "mse_local_logit_response_factor_mean": float(mse_response.mean()),
                            "bce025_local_logit_response_factor_mean": float(bce_response.mean()),
                        }
                    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["width"], row["learning_rate"], row["hidden_bias"])].append(row)
    metrics = list(rows[0])[6:]
    aggregated = []
    for (width, rate, bias), group in sorted(grouped.items()):
        aggregated.append(
            {
                "width": width,
                "learning_rate": rate,
                "hidden_bias": bias,
                "seeds": len(group),
                **{metric: float(np.mean([row[metric] for row in group])) for metric in metrics},
            }
        )
    output.mkdir(parents=True)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "aggregates.csv", aggregated)
    manifest = {
        "status": "initialization_only_descriptive_geometry",
        "source_identity": code_identity(),
        "config_sha256": digest(config_path),
        "script_sha256": digest(Path(__file__)),
        "probe": "512 independent Uniform[-1,1] contexts per seed; all actions; no feedback, rewards, or study outcomes read",
        "formula": "||grad z||^2=||h||^2+||x||^2 sum_j[v_j h_j(1-h_j)]^2+I_hidden_bias sum_j[v_j h_j(1-h_j)]^2",
        "response": "Delta z approximately -effective_weight*(s-r)*response_factor; MSE factor=rate*s*(1-s)*||grad z||^2, BCE.25 factor=.25*rate*||grad z||^2",
        "limitations": "Local first-order response is not an exact finite update, function-distance norm, convergence rate, or reward estimate. Widths use the specified independently initialized networks, not nested common features.",
        "outputs": {name: digest(output / name) for name in ("per_seed.csv", "aggregates.csv")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for row in aggregated:
        if not row["hidden_bias"] and np.isclose(row["learning_rate"], 0.01):
            print(json.dumps(row))


if __name__ == "__main__":
    main()

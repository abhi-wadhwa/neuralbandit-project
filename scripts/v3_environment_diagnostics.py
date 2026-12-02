"""Privileged, standalone representation diagnostics; never an online learner.

Run from repository root. Writes a fixed plan before computation. Exposes only
development seeds 5000..5009; 4000-range and 6000-range seeds are not accessed.
Expected rewards and logits are supervised oracle targets, NOT bandit feedback.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.special import expit

from neuralbandit.agents.committee import Committee
from neuralbandit.environments.synthetic import SyntheticEnvironment

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(5000, 5010))
CONFIG = dict(
    name="synthetic",
    family="abrupt",
    context_dim=20,
    num_actions=7,
    reward="bernoulli_nonlinear",
    nonlinear_scale=1.0,
    drift_mode="parameters",
    change_rounds=[1],
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logits(x, p):
    return (
        x @ p["linear"] / np.sqrt(x.shape[1])
        + p["bias"]
        + p["complexity_scale"]
        * (
            np.sin(3 * x) @ p["nonlinear"] / np.sqrt(x.shape[1])
            + (x[:, 0] * x[:, 1])[:, None] * p["interaction"]
        )
    )


def score(pred, truth):
    choices = pred.argmax(1)
    return dict(
        reward_rmse=float(np.sqrt(np.mean((pred - truth) ** 2))),
        policy_regret=float(np.mean(truth.max(1) - truth[np.arange(len(truth)), choices])),
        policy_reward=float(np.mean(truth[np.arange(len(truth)), choices])),
        saturation_fraction=float(np.mean((pred < 0.01) | (pred > 0.99))),
    )


def basis(x, kind):
    if kind == "mean_linear_no_intercept":
        return x
    if kind in {"mean_linear_intercept", "logit_linear_intercept"}:
        return np.c_[np.ones(len(x)), x]
    if kind == "logit_odd_exact_basis":
        return np.c_[np.ones(len(x)), x, np.sin(3 * x)]
    if kind == "logit_full_exact_basis":
        return np.c_[np.ones(len(x)), x, np.sin(3 * x), x[:, 0] * x[:, 1]]
    raise ValueError(kind)


class OracleNetwork(torch.nn.Module):
    """Seven independent width-25 sigmoid networks, matching committee topology."""

    def __init__(self, seed, bias):
        super().__init__()
        rng = np.random.default_rng(np.random.SeedSequence([seed, 503]))
        self.w1 = torch.nn.Parameter(torch.from_numpy(rng.uniform(-0.5, 0.5, (7, 20, 25))).float())
        self.w2 = torch.nn.Parameter(torch.from_numpy(rng.uniform(-0.5, 0.5, (7, 25, 1))).float())
        self.b1 = torch.nn.Parameter(torch.zeros(7, 1, 25), requires_grad=bias)
        self.b2 = torch.nn.Parameter(torch.zeros(7, 1, 1), requires_grad=False)

    def forward(self, x):
        x = x.unsqueeze(0).expand(7, -1, -1)
        h = torch.sigmoid(torch.bmm(x, self.w1) + self.b1)
        return (torch.bmm(h, self.w2) + self.b2).squeeze(-1).T


def train_oracle(seed, bias, train_x, train_mean, test_x, test_mean):
    model = OracleNetwork(seed, bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 504]))
    x = torch.tensor(train_x, dtype=torch.float32)
    y = torch.tensor(train_mean, dtype=torch.float32)
    xt = torch.tensor(test_x, dtype=torch.float32)
    loss_fn = torch.nn.MSELoss()
    rows = []
    start = time.perf_counter()
    for step in range(401):
        if step in (0, 100, 400):
            with torch.no_grad():
                test_logits = model(xt).numpy().astype(float)
                train_pred = torch.sigmoid(model(x)).numpy()
                anti = (model(xt) + model(-xt)).numpy().astype(float) / 2
            row = dict(
                steps=step,
                **score(expit(test_logits), test_mean),
                train_reward_rmse=float(np.sqrt(np.mean((train_pred - train_mean) ** 2))),
                logit_even_component_variance=float(np.var(anti, axis=0).mean()),
                elapsed_seconds=time.perf_counter() - start,
            )
            rows.append(row)
        if step == 400:
            break
        indices = rng.integers(0, len(train_x), size=512)
        optimizer.zero_grad()
        loss = loss_fn(torch.sigmoid(model(x[indices])), y[indices])
        loss.backward()
        optimizer.step()
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/v3_environment_diagnostics_mse"
    )
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError("Use a new output directory; never overwrite completed evidence")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = dict(
        schema_version=1,
        seeds=SEEDS,
        regimes=[0, 1],
        environment=CONFIG,
        train_contexts=8192,
        test_contexts=8192,
        rng_namespaces={"train": 501, "test": 502, "network_init": 503, "batch_indices": 504},
        neural=dict(
            width=25,
            hidden_bias=[False, True],
            output_bias=False,
            optimizer="Adam",
            learning_rate=0.01,
            batch_size=512,
            steps=400,
            reported_steps=[0, 100, 400],
            loss="MSELoss on sigmoid outputs",
            target="true conditional expected reward",
        ),
        oracle_only=True,
        no_bandit_performance_claim=True,
        source_hash=sha(ROOT / "src/neuralbandit/environments/synthetic.py"),
        committee_hash=sha(ROOT / "src/neuralbandit/agents/committee.py"),
        script_hash=sha(Path(__file__)),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__),
    )
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows, world_rows, neural_rows = [], [], []
    for seed in SEEDS:
        env = SyntheticEnvironment(CONFIG, 2, seed)
        train_x = np.random.default_rng(np.random.SeedSequence([seed, 501])).uniform(
            -1, 1, (8192, 20)
        )
        test_x = np.random.default_rng(np.random.SeedSequence([seed, 502])).uniform(
            -1, 1, (8192, 20)
        )
        for regime in (0, 1):
            p = env._parameters[regime]
            tz, vz = logits(train_x, p), logits(test_x, p)
            tm, vm = expit(tz), expit(vz)
            np.testing.assert_allclose(
                expit(logits(env._contexts[regime : regime + 1].astype(float), p)),
                env._expected[regime : regime + 1],
                atol=1e-14,
            )
            even = (vz + logits(-test_x, p)) / 2
            theoretical_floor = float(
                p["complexity_scale"] ** 2 * np.mean(p["interaction"] ** 2) / 9
            )
            observed_even_mse = float(np.mean((even - p["bias"]) ** 2))
            world_rows.append(
                dict(
                    seed=seed,
                    regime=regime,
                    complexity_scale=p["complexity_scale"],
                    oracle_reward=float(vm.max(1).mean()),
                    uniform_reward=float(vm.mean()),
                    no_hidden_bias_logit_mse_lower_bound=theoretical_floor,
                    empirical_even_logit_mse=observed_even_mse,
                    target_logit_variance=float(np.var(vz, axis=0).mean()),
                )
            )
            constant = np.repeat(tm.mean(0)[None, :], len(test_x), axis=0)
            rows.append(
                dict(seed=seed, regime=regime, model="constant_train_mean", **score(constant, vm))
            )
            for kind in (
                "mean_linear_no_intercept",
                "mean_linear_intercept",
                "logit_linear_intercept",
                "logit_odd_exact_basis",
                "logit_full_exact_basis",
            ):
                train_design, test_design = basis(train_x, kind), basis(test_x, kind)
                target = tz if kind.startswith("logit") else tm
                coef = np.linalg.lstsq(train_design, target, rcond=None)[0]
                pred = test_design @ coef
                if kind.startswith("logit"):
                    pred = expit(pred)
                rows.append(dict(seed=seed, regime=regime, model=kind, **score(pred, vm)))
                if kind == "logit_full_exact_basis":
                    np.testing.assert_allclose(pred, vm, atol=1e-12)
            # Validate the symmetry identity against the ACTUAL project committee.
            committee = Committee(
                20,
                7,
                dict(hidden_sizes=[25], learning_rates=[0.1], bias=False),
                np.random.default_rng(seed),
            )
            group = committee.groups[0]
            xsmall = test_x[:32]
            hidden_plus = expit(np.einsum("nd,kdh->nkh", xsmall, group["w1"][0]))
            hidden_minus = expit(np.einsum("nd,kdh->nkh", -xsmall, group["w1"][0]))
            pair_logits = np.einsum("nkh,kh->nk", hidden_plus + hidden_minus, group["w2"][0])
            np.testing.assert_allclose(
                pair_logits, np.tile(group["w2"][0].sum(1), (32, 1)), atol=1e-12
            )
            for bias in (False, True):
                for record in train_oracle(seed, bias, train_x, tm, test_x, vm):
                    neural_rows.append(dict(seed=seed, regime=regime, bias=bias, **record))
            print(json.dumps(dict(seed=seed, regime=regime, status="complete")), flush=True)
    write_csv(output / "oracle_regression.csv", rows)
    write_csv(output / "world_symmetry.csv", world_rows)
    write_csv(output / "oracle_neural.csv", neural_rows)
    result = dict(
        plan_hash=sha(output / "plan.json"),
        status="completed",
        seeds=SEEDS,
        files={
            name: sha(output / name)
            for name in ("oracle_regression.csv", "world_symmetry.csv", "oracle_neural.csv")
        },
    )
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

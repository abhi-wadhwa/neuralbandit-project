"""Read-only scientific environment audit; run from the repository root.

No learner is trained and no existing run is modified. Oracle access is restricted
to this diagnostic, never supplied to an online policy. Seeds 1000..1009 are now
development seeds, not eligible for a final untouched evaluation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit

from neuralbandit.environments.synthetic import SyntheticEnvironment

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEEDS = list(range(1000, 1010))


def probabilities(env, x, regime):
    """Independent evaluator implementation, checked against stored rounds."""
    p = env._parameters[0 if env.drift_mode == "label_permutation" else regime]
    z = x @ p["linear"] / np.sqrt(env.context_dim) + p["bias"]
    if env.reward_kind == "bernoulli_nonlinear":
        z += p["complexity_scale"] * (
            np.sin(3 * x) @ p["nonlinear"] / np.sqrt(env.context_dim)
            + (x[:, 0] * x[:, 1])[:, None] * p["interaction"]
        )
    if env.drift_mode == "label_permutation":
        z = np.roll(z, regime % env.num_actions, axis=1)
    return expit(z)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    regimes, transitions, stream_rows, historical, files = [], [], [], [], {}
    base = dict(
        name="synthetic",
        context_dim=20,
        num_actions=7,
        nonlinear_scale=1.0,
        drift_interval=5000,
        gradual_width=1000,
        irregular_min_dwell=3000,
        irregular_max_dwell=7000,
    )
    for seed in SEEDS:
        x = np.random.default_rng(np.random.SeedSequence([seed, 881])).uniform(-1, 1, (16384, 20))
        # Independent train/test halves for a supervised linear approximation to
        # conditional expected reward. This is a diagnostic, NOT a bandit baseline.
        design = np.c_[np.ones(len(x)), x]
        for mode, reward in [
            ("parameters", "bernoulli_nonlinear"),
            ("label_permutation", "bernoulli_nonlinear"),
            ("parameters", "bernoulli_linear"),
        ]:
            env = SyntheticEnvironment(
                dict(base, family="abrupt", drift_mode=mode, reward=reward), 20000, seed
            )
            previous = None
            for r in range(4):
                probs = probabilities(env, x, r)
                check = np.arange(r * 5000, r * 5000 + 32)
                np.testing.assert_allclose(
                    probabilities(env, env._contexts[check].astype(float), r),
                    env._expected[check],
                    atol=1e-14,
                )
                best = probs.argmax(1)
                shares = np.bincount(best, minlength=7) / len(x)
                q = np.sort(probs, axis=1)
                coef = np.linalg.lstsq(design[:8192], probs[:8192], rcond=None)[0]
                pred = design[8192:] @ coef
                choice = pred.argmax(1)
                test = probs[8192:]
                rmse = np.sqrt(np.mean((test - pred) ** 2))
                linear_regret = np.mean(test.max(1) - test[np.arange(8192), choice])
                regimes.append(
                    dict(
                        seed=seed,
                        drift_mode=mode,
                        reward=reward,
                        regime=r,
                        complexity_scale=env._parameters[0 if mode == "label_permutation" else r][
                            "complexity_scale"
                        ],
                        oracle=float(probs.max(1).mean()),
                        chance=float(probs.mean()),
                        best_constant=float(probs.mean(0).max()),
                        oracle_gap=float((q[:, -1] - q[:, -2]).mean()),
                        max_best_action_share=float(shares.max()),
                        min_best_action_share=float(shares.min()),
                        best_action_entropy=float(
                            -(shares[shares > 0] * np.log(shares[shares > 0])).sum()
                        ),
                        linear_reward_rmse=float(rmse),
                        linear_policy_oracle_gap=float(linear_regret),
                    )
                )
                if previous is not None:
                    oldbest = previous.argmax(1)
                    transitions.append(
                        dict(
                            seed=seed,
                            drift_mode=mode,
                            reward=reward,
                            regime=r,
                            optimal_action_switch=float(np.mean(oldbest != best)),
                            stale_oracle_regret=float(
                                np.mean(probs.max(1) - probs[np.arange(len(x)), oldbest])
                            ),
                            mean_absolute_reward_shift=float(np.abs(probs - previous).mean()),
                            oracle_shift=float(probs.max(1).mean() - previous.max(1).mean()),
                        )
                    )
                previous = probs
        for family in ("stationary", "abrupt", "gradual", "irregular"):
            env = SyntheticEnvironment(
                dict(base, family=family, drift_mode="parameters", reward="bernoulli_nonlinear"),
                20000,
                seed,
            )
            p = env._expected
            stream_rows.append(
                dict(
                    seed=seed,
                    family=family,
                    changes=len(env.changes),
                    change_rounds=json.dumps(env.changes.tolist()),
                    oracle=float(p.max(1).mean()),
                    chance=float(p.mean()),
                    data_hash=env.manifest()["data_hash"],
                )
            )
    for suite in ("pilot", "covtype_pilot", "pipeline_tuning", "pipeline_evaluation"):
        for path in sorted((ROOT / "runs/final" / suite).glob("*/summary.json")):
            summary = json.loads(path.read_text())
            diagnostic = np.load(path.parent / "diagnostics.npz")
            entropy = qmax = float("nan")
            if "model_probabilities" in diagnostic:
                q = diagnostic["model_probabilities"]
                entropy = float(np.mean(-np.sum(q * np.log(np.maximum(q, 1e-300)), axis=-1)))
                qmax = float(q.max(-1).mean())
            row = dict(
                suite=suite,
                run_id=summary["run_id"],
                seed=summary["seed"],
                environment=summary["environment"],
                algorithm=summary["algorithm"],
                horizon=summary["horizon"],
                snapshots=len(diagnostic["rounds"]),
                mean_snapshot_entropy=entropy,
                mean_snapshot_max_probability=qmax,
            )
            historical.append(row)
            files[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    write_csv("regimes.csv", regimes)
    write_csv("transitions.csv", transitions)
    write_csv("streams.csv", stream_rows)
    write_csv("historical_diagnostics.csv", historical)
    meta = dict(
        seeds=SEEDS,
        horizon=20000,
        probe_size=16384,
        probe_seed_namespace=881,
        base_config=base,
        historical_summary_hashes=files,
        source_hash=hashlib.sha256(
            (ROOT / "src/neuralbandit/environments/synthetic.py").read_bytes()
        ).hexdigest(),
        audit_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__),
        output_hashes={
            name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            for name in (
                "regimes.csv",
                "transitions.csv",
                "streams.csv",
                "historical_diagnostics.csv",
            )
        },
        diagnostic_only=True,
        learner_training=False,
    )
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    for mode, reward in [
        ("parameters", "bernoulli_nonlinear"),
        ("label_permutation", "bernoulli_nonlinear"),
        ("parameters", "bernoulli_linear"),
    ]:
        subset = [r for r in regimes if r["drift_mode"] == mode and r["reward"] == reward]
        changes = [r for r in transitions if r["drift_mode"] == mode and r["reward"] == reward]
        print(mode, reward)
        for parity in (0, 1):
            sub = [r for r in subset if r["regime"] % 2 == parity]
            print(
                "parity",
                parity,
                {
                    key: round(float(np.mean([r[key] for r in sub])), 6)
                    for key in (
                        "oracle",
                        "chance",
                        "best_constant",
                        "oracle_gap",
                        "max_best_action_share",
                        "linear_reward_rmse",
                        "linear_policy_oracle_gap",
                    )
                },
            )
        print(
            "changes",
            {
                key: round(float(np.mean([r[key] for r in changes])), 6)
                for key in (
                    "optimal_action_switch",
                    "stale_oracle_regret",
                    "mean_absolute_reward_shift",
                )
            },
        )


if __name__ == "__main__":
    main()

"""Fixed selected-feedback logs: architecture/loss/weighting diagnostic.

No deployed policy is evaluated by its training rewards. Every learner receives
the same (x, chosen action, observed scalar reward, true logging propensity).
Privileged means occur only in the evaluator, never in fit functions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from neuralbandit.agents.committee import Committee
from neuralbandit.data.manifests import array_sha256, object_sha256
from neuralbandit.environments.synthetic import SyntheticEnvironment

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(5000, 5004))
D, K, TRAIN, TEST = 20, 7, 4000, 1024
WIDTHS, RATES = [1, 5, 25, 50, 100], [0.001, 0.01, 0.1]
ENVIRONMENT = dict(
    name="synthetic",
    family="stationary",
    context_dim=D,
    num_actions=K,
    reward="bernoulli_nonlinear",
    nonlinear_scale=1.0,
    drift_mode="parameters",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
        for p in sorted((ROOT / "src/neuralbandit").rglob("*.py"))
    }


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def teacher_means(x, parameter):
    z = x @ parameter["linear"] / np.sqrt(D) + parameter["bias"]
    z += parameter["complexity_scale"] * (
        np.sin(3 * x) @ parameter["nonlinear"] / np.sqrt(D)
        + (x[:, 0] * x[:, 1])[:, None] * parameter["interaction"]
    )
    return expit(z)


@dataclass(frozen=True)
class SelectedLog:
    contexts: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    propensities: np.ndarray


def make_logs(seed, output):
    env = SyntheticEnvironment(ENVIRONMENT, TRAIN, seed)
    x = env._contexts.astype(np.float64)
    test_x = np.random.default_rng(np.random.SeedSequence([seed, 520])).uniform(-1, 1, (TEST, D))
    test_means = teacher_means(test_x, env._parameters[0])
    np.testing.assert_allclose(
        teacher_means(x[:32], env._parameters[0]), env._expected[:32], atol=1e-14
    )
    coefficients = np.random.default_rng(np.random.SeedSequence([seed, 521])).normal(size=(D, K))
    biased_p = 0.05 / K + 0.95 * softmax((x @ coefficients / np.sqrt(D)) / 0.2, axis=1)
    action_uniforms = np.random.default_rng(np.random.SeedSequence([seed, 522])).random(TRAIN)
    records = []
    for policy in ("uniform", "context_biased"):
        probabilities = np.full((TRAIN, K), 1 / K) if policy == "uniform" else biased_p
        cumulative = probabilities.cumsum(1)
        cumulative[:, -1] = 1.0
        actions = (action_uniforms[:, None] > cumulative).sum(1)
        propensities = probabilities[np.arange(TRAIN), actions]
        rewards = env._potential[np.arange(TRAIN), actions].astype(np.float64)
        path = output / "data" / f"seed{seed}_{policy}.npz"
        # Only selected scalar rewards are stored in the learner's log.
        np.savez_compressed(
            path, contexts=x, actions=actions, rewards=rewards, propensities=propensities
        )
        counts = np.bincount(actions, minlength=K)
        weights = 1 / (K * propensities)
        metadata = dict(
            seed=seed,
            policy=policy,
            path=str(path.relative_to(output)),
            file_sha256=sha(path),
            action_counts=counts.tolist(),
            min_observed_propensity=float(propensities.min()),
            max_normalized_weight=float(weights.max()),
            normalized_weight_ess=float(weights.sum() ** 2 / np.square(weights).sum()),
            array_hashes={
                name: array_sha256(value)
                for name, value in dict(
                    contexts=x, actions=actions, rewards=rewards, propensities=propensities
                ).items()
            },
        )
        metadata["data_hash"] = object_sha256(metadata["array_hashes"])
        records.append(metadata)
    eval_path = output / "data" / f"seed{seed}_evaluator_only.npz"
    np.savez_compressed(
        eval_path, contexts=test_x, expected_rewards=test_means, logger_coefficients=coefficients
    )
    return records, dict(
        seed=seed,
        path=str(eval_path.relative_to(output)),
        file_sha256=sha(eval_path),
        contexts_sha256=array_sha256(test_x),
        expected_rewards_sha256=array_sha256(test_means),
        oracle_reward=float(test_means.max(1).mean()),
    )


def cells():
    result = []
    for bias in (False, True):
        for loss in ("half_squared_error", "binary_cross_entropy"):
            for weighting in ("none", "normalized_ips"):
                result.append(
                    dict(
                        label=f"hb{int(bias)}_{'mse' if loss == 'half_squared_error' else 'bce'}_{weighting}",
                        hidden_bias=bias,
                        loss=loss,
                        loss_scale=1.0 if loss == "half_squared_error" else 0.25,
                        weighting=weighting,
                    )
                )
    result.append(
        dict(
            label="anchor_hb0_mse_summed_ips",
            hidden_bias=False,
            loss="half_squared_error",
            loss_scale=1.0,
            weighting="summed_ips",
        )
    )
    return result


def weights(committee):
    return {
        f"group{i}_{key}": group[key]
        for i, group in enumerate(committee.groups)
        for key in ("w1", "w2", "b1", "b2")
    }


def weights_hash(committee):
    return object_sha256({name: array_sha256(value) for name, value in weights(committee).items()})


def fit_neural(log, seed, cell):
    config = dict(
        hidden_sizes=WIDTHS,
        learning_rates=RATES,
        hidden_bias=cell["hidden_bias"],
        output_bias=False,
        bias=False,
        bias_initialization="zero",
        loss=cell["loss"],
        loss_scale=cell["loss_scale"],
        track_update_norms=True,
    )
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
    committee = Committee(D, K, config, rng)
    initial_hash = weights_hash(committee)
    norm_sum, norm_max = np.zeros(15), np.zeros(15)
    start = time.perf_counter()
    for x, action, reward, p in zip(
        log.contexts, log.actions, log.rewards, log.propensities, strict=True
    ):
        used_p = 1.0 if cell["weighting"] == "none" else float(p)
        gradient_scale = 1 / K if cell["weighting"] == "normalized_ips" else 1.0
        committee.update(x, int(action), float(reward), used_p, gradient_scale=gradient_scale)
        norm_sum += committee.last_update_norms
        norm_max = np.maximum(norm_max, committee.last_update_norms)
    return committee, initial_hash, norm_sum / TRAIN, norm_max, time.perf_counter() - start


def predict(committee, contexts):
    predictions = np.empty((len(contexts), 15, K))
    for begin in range(0, len(contexts), 128):
        x = contexts[begin : begin + 128]
        outputs = []
        for group in committee.groups:
            h = expit(np.einsum("nd,mkdh->nmkh", x, group["w1"], optimize=False) + group["b1"])
            outputs.append(
                expit(np.einsum("nmkh,mkh->nmk", h, group["w2"], optimize=False) + group["b2"])
            )
        predictions[begin : begin + len(x)] = np.concatenate(outputs, axis=1)
    np.testing.assert_allclose(predictions[0], committee.predict_all(contexts[0]), atol=1e-14)
    return predictions


def evaluate(prediction, means):
    # Ridge scores need not be probabilities; preserve raw action ordering.
    action = prediction.argmax(1)
    clipped = np.clip(prediction, 1e-12, 1 - 1e-12)
    cross_entropy = -means * np.log(clipped) - (1 - means) * np.log1p(-clipped)
    entropy = -means * np.log(means) - (1 - means) * np.log1p(-means)
    return dict(
        brier_excess=float(np.square(clipped - means).mean()),
        expected_log_loss=float(cross_entropy.mean()),
        log_loss_excess=float((cross_entropy - entropy).mean()),
        greedy_policy_regret=float((means.max(1) - means[np.arange(len(means)), action]).mean()),
        saturation_fraction=float(((prediction < 0.01) | (prediction > 0.99)).mean()),
        probability_clipping_fraction=float(
            ((prediction < 1e-12) | (prediction > 1 - 1e-12)).mean()
        ),
    )


def fit_ridge(log):
    design = np.c_[log.contexts, np.ones(TRAIN)]
    coefficients = np.empty((D + 1, K))
    for action in range(K):
        selected = log.actions == action
        x, y = design[selected], log.rewards[selected]
        coefficients[:, action] = np.linalg.solve(x.T @ x + np.eye(D + 1), x.T @ y)
    return coefficients


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/v3_replay_diagnostics")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError("Choose a new output directory; never overwrite evidence")
    output.mkdir(parents=True)
    (output / "data").mkdir()
    (output / "checkpoints").mkdir()
    frozen_source = source_hashes()
    protocol = dict(
        schema_version=1,
        created_at=datetime.now(UTC).isoformat(),
        seeds=SEEDS,
        train_rounds=TRAIN,
        independent_test_contexts=TEST,
        environment=ENVIRONMENT,
        widths=WIDTHS,
        rates=RATES,
        neural_cells=cells(),
        primary_diagnostic_model=dict(width=25, learning_rate=0.01),
        ridge=dict(regularization=1.0, intercept=True, regularize_intercept=True, weighting="none"),
        logging_policies=["uniform", "0.05/K+0.95*softmax((x@N(0,1)/sqrt(D))/0.2)"],
        rng_namespaces=dict(
            test=520,
            logger_coefficients=521,
            action_uniforms=522,
            training_contexts="production environment",
            rewards="production potential outcomes",
            model_init="SeedSequence(seed).spawn(3)[0]",
        ),
        normalized_ips="gradient_scale=(1/K),propensity=p; exact multiplier1/(Kp)",
        weighting_none="gradient_scale=1,propensity=1",
        anchor="gradient_scale=1,propensity=p",
        no_selector=True,
        selected_rewards_only=True,
        online_performance_claim=False,
        script_hash=sha(Path(__file__)),
        source_hashes=frozen_source,
        versions=dict(numpy=np.__version__, scipy=scipy.__version__),
    )
    save_json(output / "protocol.json", protocol)
    log_records, evaluator_records = [], []
    for seed in SEEDS:
        logs, evaluator = make_logs(seed, output)
        log_records.extend(logs)
        evaluator_records.append(evaluator)
    save_json(
        output / "plan.json",
        dict(
            protocol_sha256=sha(output / "protocol.json"),
            logs=log_records,
            evaluators=evaluator_records,
            status="frozen_before_training",
        ),
    )
    metrics, run_records, equality = [], [], []
    for record in log_records:
        seed, policy = record["seed"], record["policy"]
        with np.load(output / record["path"]) as stored:
            log = SelectedLog(
                **{
                    key: stored[key].copy()
                    for key in ("contexts", "actions", "rewards", "propensities")
                }
            )
        with np.load(output / "data" / f"seed{seed}_evaluator_only.npz") as stored:
            test_x, means = stored["contexts"].copy(), stored["expected_rewards"].copy()
        initial_hash = None
        for cell in cells():
            committee, start_hash, step_mean, step_max, elapsed = fit_neural(log, seed, cell)
            if initial_hash is None:
                initial_hash = start_hash
            assert start_hash == initial_hash, (
                "Architecture/loss cells must share exact initialization"
            )
            predictions = predict(committee, test_x)
            final_hash, prediction_hash = weights_hash(committee), array_sha256(predictions)
            checkpoint = output / "checkpoints" / f"seed{seed}_{policy}_{cell['label']}.npz"
            np.savez_compressed(checkpoint, **weights(committee), test_predictions=predictions)
            run = dict(
                seed=seed,
                policy=policy,
                cell=cell["label"],
                data_hash=record["data_hash"],
                initial_weights_hash=start_hash,
                final_weights_hash=final_hash,
                predictions_hash=prediction_hash,
                elapsed_seconds=elapsed,
                checkpoint=str(checkpoint.relative_to(output)),
                checkpoint_sha256=sha(checkpoint),
            )
            run_records.append(run)
            if policy == "uniform" and cell["weighting"] == "normalized_ips":
                other_label = cell["label"].replace("normalized_ips", "none")
                other = output / "checkpoints" / f"seed{seed}_{policy}_{other_label}.npz"
                with np.load(other) as stored:
                    assert np.array_equal(stored["test_predictions"], predictions)
                    assert all(
                        np.array_equal(stored[name], value)
                        for name, value in weights(committee).items()
                    )
                equality.append(
                    dict(
                        seed=seed,
                        cell=cell["label"],
                        paired_cell=other_label,
                        exact_all_weights=True,
                        exact_all_predictions=True,
                    )
                )
            for index, (width, rate) in enumerate(committee.model_specs):
                metrics.append(
                    dict(
                        seed=seed,
                        policy=policy,
                        cell=cell["label"],
                        model=f"width{width}_lr{rate:g}",
                        width=width,
                        learning_rate=rate,
                        primary_model=width == 25 and rate == 0.01,
                        **evaluate(predictions[:, index], means),
                        step_norm_mean=float(step_mean[index]),
                        step_norm_max=float(step_max[index]),
                    )
                )
            metrics.append(
                dict(
                    seed=seed,
                    policy=policy,
                    cell=cell["label"],
                    model="ensemble_mean_prediction",
                    width="",
                    learning_rate="",
                    primary_model=False,
                    **evaluate(predictions.mean(1), means),
                    step_norm_mean="",
                    step_norm_max="",
                )
            )
            print(
                json.dumps(dict(seed=seed, policy=policy, cell=cell["label"], status="complete")),
                flush=True,
            )
        ridge = fit_ridge(log)
        ridge_predictions = np.c_[test_x, np.ones(TEST)] @ ridge
        metrics.append(
            dict(
                seed=seed,
                policy=policy,
                cell="ridge_same_log",
                model="ridge",
                width="",
                learning_rate="",
                primary_model=False,
                **evaluate(ridge_predictions, means),
                step_norm_mean="",
                step_norm_max="",
            )
        )
        assert source_hashes() == frozen_source, "Scientific source changed during experiment"
    write_csv(output / "metrics.csv", metrics)
    save_json(output / "runs.json", run_records)
    save_json(output / "uniform_exact_equivalence.json", equality)
    save_json(
        output / "manifest.json",
        dict(
            status="completed",
            neural_fits=len(run_records),
            neural_updates=len(run_records) * TRAIN,
            ridge_fits=len(log_records),
            plan_sha256=sha(output / "plan.json"),
            protocol_sha256=sha(output / "protocol.json"),
            output_hashes={
                name: sha(output / name)
                for name in ("metrics.csv", "runs.json", "uniform_exact_equivalence.json")
            },
            matched_initialization_checked=True,
            exact_uniform_pairs=len(equality),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

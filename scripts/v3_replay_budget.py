"""Exploratory same-data one-pass versus ten-pass SGD diagnostic.

Uses the already inspected locked replay logs. No new worlds or oracle training
labels, no optimizer search, no early stopping, and no online matrix changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from v3_replay_diagnostics import ROOT, evaluate, save_json, sha, source_hashes, weights

from neuralbandit.agents.committee import Committee
from neuralbandit.data.manifests import array_sha256


def initialize_representative(seed):
    config = dict(
        hidden_sizes=[1, 5, 25, 50, 100],
        learning_rates=[0.001, 0.01, 0.1],
        hidden_bias=False,
        output_bias=False,
        bias=False,
        bias_initialization="zero",
        loss="half_squared_error",
        loss_scale=1.0,
        track_update_norms=True,
    )
    full = Committee(20, 7, config, np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0]))
    single = Committee(
        20, 7, dict(config, hidden_sizes=[25], learning_rates=[0.01]), np.random.default_rng(0)
    )
    for key in ("w1", "w2", "b1", "b2", "rates"):
        single.groups[0][key] = full.groups[2][key][1:2].copy()
    return single


def predict_single(committee, contexts):
    group = committee.groups[0]
    result = np.empty((len(contexts), 7))
    for start in range(0, len(contexts), 128):
        x = contexts[start : start + 128]
        h = expit(np.einsum("nd,mkdh->nmkh", x, group["w1"], optimize=False) + group["b1"])
        values = expit(np.einsum("nmkh,mkh->nmk", h, group["w2"], optimize=False) + group["b2"])
        result[start : start + len(x)] = values[:, 0]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/v3_replay_diagnostics")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/v3_replay_budget")
    args = parser.parse_args()
    source, output = args.input, args.output
    if output.exists():
        raise FileExistsError("Do not overwrite prior evidence")
    old_manifest = json.loads((source / "manifest.json").read_text())
    old_plan = json.loads((source / "plan.json").read_text())
    runs = json.loads((source / "runs.json").read_text())
    assert old_manifest["status"] == "completed"
    assert sha(source / "plan.json") == old_manifest["plan_sha256"]
    references = [run for run in runs if run["cell"] == "hb0_mse_none"]
    assert len(references) == 8
    for record in old_plan["logs"] + old_plan["evaluators"]:
        assert sha(source / record["path"]) == record["file_sha256"]
    for run in references:
        assert sha(source / run["checkpoint"]) == run["checkpoint_sha256"]
    frozen_source = source_hashes()
    output.mkdir(parents=True)
    protocol = dict(
        status="frozen_before_new_fits",
        exploratory=True,
        reason="same already inspected data, isolate additional SGD fitting budget",
        seeds=[5000, 5001, 5002, 5003],
        loggers=["uniform", "context_biased"],
        unique_selected_observations=4000,
        evaluations_at_epochs=[1, 10],
        epochs=10,
        updates_per_epoch=4000,
        width=25,
        learning_rate=0.01,
        optimizer="SGD",
        loss="half_squared_error",
        weighting="none",
        hidden_bias=False,
        output_bias=False,
        initialization="extract model7,group2/rate1 from original full15member initialization",
        order="epoch1 original order;epochs2..10 independent permutation SeedSequence([seed,530,epoch])",
        no_new_data=True,
        no_oracle_labels=True,
        no_early_stopping=True,
        source_hashes=frozen_source,
        script_hash=sha(Path(__file__)),
        helper_script_hash=sha(ROOT / "scripts/v3_replay_diagnostics.py"),
        input_manifest_hash=sha(source / "manifest.json"),
        input_plan_hash=sha(source / "plan.json"),
        references=references,
        input_logs=old_plan["logs"],
        evaluators=old_plan["evaluators"],
    )
    save_json(output / "protocol.json", protocol)
    records, equivalences, outputs = [], [], []
    for ref in references:
        seed, policy = ref["seed"], ref["policy"]
        log_record = next(
            x for x in old_plan["logs"] if x["seed"] == seed and x["policy"] == policy
        )
        with np.load(source / log_record["path"]) as log:
            contexts, actions, rewards = (log[x].copy() for x in ("contexts", "actions", "rewards"))
        with np.load(source / "data" / f"seed{seed}_evaluator_only.npz") as evaluator:
            test_contexts, means = (
                evaluator["contexts"].copy(),
                evaluator["expected_rewards"].copy(),
            )
        committee = initialize_representative(seed)
        step_sum, step_max, elapsed = 0.0, 0.0, 0.0
        orders = []
        for epoch in range(1, 11):
            order = (
                np.arange(4000)
                if epoch == 1
                else np.random.default_rng(np.random.SeedSequence([seed, 530, epoch])).permutation(
                    4000
                )
            )
            orders.append(array_sha256(order))
            start = time.perf_counter()
            for index in order:
                # Only the selected action's sampled scalar reward enters SGD.
                committee.update(contexts[index], int(actions[index]), float(rewards[index]), 1.0)
                norm = float(committee.last_update_norms[0])
                step_sum += norm
                step_max = max(step_max, norm)
            elapsed += time.perf_counter() - start
            if epoch not in (1, 10):
                continue
            prediction = predict_single(committee, test_contexts)
            if epoch == 1:
                with np.load(source / ref["checkpoint"]) as checkpoint:
                    exact_weights = all(
                        np.array_equal(committee.groups[0][key], checkpoint[f"group2_{key}"][1:2])
                        for key in ("w1", "w2", "b1", "b2")
                    )
                    exact_predictions = np.array_equal(
                        prediction, checkpoint["test_predictions"][:, 7]
                    )
                equivalences.append(
                    dict(
                        seed=seed,
                        policy=policy,
                        exact_weights=exact_weights,
                        exact_predictions=exact_predictions,
                    )
                )
                if not exact_weights or not exact_predictions:
                    save_json(output / "failed_equivalence.json", equivalences)
                    raise AssertionError(
                        "First pass must reproduce original member bitwise; do not continue"
                    )
            checkpoint_path = output / f"seed{seed}_{policy}_epoch{epoch}.npz"
            np.savez_compressed(checkpoint_path, **weights(committee), test_predictions=prediction)
            outputs.append(dict(path=checkpoint_path.name, sha256=sha(checkpoint_path)))
            records.append(
                dict(
                    seed=seed,
                    policy=policy,
                    epoch=epoch,
                    unique_observations=4000,
                    selected_action_gradient_updates=4000 * epoch,
                    train_elapsed_seconds=elapsed,
                    step_norm_mean=step_sum / (4000 * epoch),
                    step_norm_max=step_max,
                    **evaluate(prediction, means),
                )
            )
            print(
                json.dumps(dict(seed=seed, policy=policy, epoch=epoch, status="complete")),
                flush=True,
            )
        save_json(output / f"seed{seed}_{policy}_orders.json", orders)
        assert source_hashes() == frozen_source
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    save_json(output / "epoch1_exact_equivalence.json", equivalences)
    save_json(
        output / "manifest.json",
        dict(
            status="completed",
            protocol_hash=sha(output / "protocol.json"),
            fit_trajectories=8,
            total_selected_action_updates=320000,
            outputs=outputs,
            metrics_hash=sha(output / "metrics.csv"),
            equivalence_hash=sha(output / "epoch1_exact_equivalence.json"),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

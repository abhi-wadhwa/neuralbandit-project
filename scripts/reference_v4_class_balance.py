"""Execute the separately declared descriptive class-recall diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from reference_v4_publication import ROOT, digest, require, verified_gate

from neuralbandit.data.manifests import array_sha256


def class_metrics(labels, rewards, classes=7):
    require(labels.ndim == rewards.ndim == 1 and labels.size > 0, "Expected nonempty vectors")
    require(labels.shape == rewards.shape, "Mismatched label/reward lengths")
    require(np.issubdtype(labels.dtype, np.integer), "Class labels must be integers")
    require(np.all((rewards == 0) | (rewards == 1)), "Nonbinary correctness rewards")
    require(np.all((labels >= 0) & (labels < classes)), "Invalid class labels")
    support = np.bincount(labels, minlength=classes)
    correct = np.bincount(labels, weights=rewards, minlength=classes)
    recall = np.divide(correct, support, out=np.full(classes, np.nan), where=support > 0)
    macro = float(recall.mean()) if np.all(support > 0) else None
    return support, correct, recall, macro, float(rewards.mean())


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze(output):
    require(not output.exists(), "Choose a new diagnostic output directory")
    verified_gate()  # Rechecks every bound input, not only a success flag.
    inputs = {}

    def bound(relative):
        path = ROOT / relative
        inputs[relative] = digest(path)
        return path

    plan = json.loads(bound("artifacts/reference_v4_class_balance_plan.json").read_text())
    require(
        digest(bound("scripts/reference_v4_publication.py")) == plan["publication_script_sha256"],
        "Changed publication gate helper bound by diagnostic plan",
    )
    require(
        digest(ROOT / "artifacts/reference_v4_plan.json") == plan["reference_plan_sha256"],
        "Changed reference plan",
    )
    require(
        digest(ROOT / "configs/reference_v4.yaml") == plan["reference_config_sha256"],
        "Changed reference configuration",
    )
    validation = json.loads(
        bound("artifacts/reference_v4_label_reconstruction_validation.json").read_text()
    )
    require(validation["status"] == "passed", "Label reconstruction not validated")
    require(
        digest(bound("scripts/reference_v4_label_reconstruction.py"))
        == validation["script_sha256"],
        "Changed validated label-reconstruction script",
    )
    for relative, expected in validation["input_sha256"].items():
        require(digest(bound(relative)) == expected, f"Changed reconstruction input {relative}")
    bound("artifacts/reference_v4_independent_validation.json")
    with bound("artifacts/reference_v4_analysis/per_seed.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    require(len(original) == 100, "Wrong reference cohort")
    data_path = bound("data/covtype/covtype_raw.npz")
    data_sha = digest(data_path)
    with np.load(data_path, allow_pickle=False) as arrays:
        raw_labels = arrays["y"]
    label_sha = array_sha256(raw_labels)
    per_class, per_seed = [], []
    grouped = defaultdict(list)
    for row in original:
        prefix = "runs/reference_v4/" + row["run_id"] + "/"
        world = json.loads(bound(prefix + "manifest.json").read_text())["environment_manifest"]
        require(world["dataset"]["array_file_sha256"] == data_sha, "Dataset bytes differ")
        require(world["dataset"]["labels_sha256"] == label_sha, "Label-array identity differs")
        shuffle = np.random.default_rng(np.random.SeedSequence([world["shuffle_seed"], 202]))
        order = shuffle.permutation(np.arange(len(raw_labels)))
        require(array_sha256(order) == world["stream_indices_sha256"], "Stream order differs")
        rounds = np.arange(world["horizon"] - 100000, world["horizon"])
        indices = order[(world["start_offset"] + rounds) % len(order)]
        shifts = np.searchsorted(np.asarray(world["change_rounds"]), rounds, side="right")
        require(np.unique(shifts).size == 1, "Window unexpectedly crosses a regime boundary")
        labels = (raw_labels[indices] + shifts) % 7
        # Only trusted, locally generated, hash-verified project checkpoints are loaded.
        with bound(prefix + "checkpoint.pt").open("rb") as stream:
            checkpoint = pickle.load(stream)
        require(checkpoint["completed_rounds"] == 2500000, "Incomplete checkpoint")
        rewards = np.asarray(checkpoint["rewards"])[-100000:]
        support, correct, recalls, macro, micro = class_metrics(labels, rewards)
        require(abs(micro - float(row["last_100k_accuracy"])) < 1e-12, "Micro mismatch")
        base = {key: row[key] for key in ["environment", "method", "seed", "run_id"]}
        for c in range(7):
            per_class.append(
                dict(
                    **base,
                    observed_class=c,
                    support=int(support[c]),
                    correct=int(correct[c]),
                    recall=float(recalls[c]) if support[c] else None,
                )
            )
        metric = dict(**base, micro_accuracy=micro, macro_recall=macro)
        per_seed.append(metric)
        grouped[row["environment"], row["method"]].append(metric)
        del checkpoint
    means = []
    for (environment, method), records in sorted(grouped.items()):
        require(len(records) == 10, "Incomplete seed group")
        result = dict(environment=environment, method=method, n_seeds=10)
        for metric in ["micro_accuracy", "macro_recall"]:
            values = [r[metric] for r in records]
            available = all(v is not None for v in values)
            result[metric + "_mean"] = float(np.mean(values)) if available else None
            result[metric + "_sd"] = float(np.std(values, ddof=1)) if available else None
        means.append(result)
    class_groups = defaultdict(list)
    for row in per_class:
        class_groups[row["environment"], row["method"], row["observed_class"]].append(row)
    class_means = []
    for (environment, method, class_id), records in sorted(class_groups.items()):
        require(len(records) == 10, "Incomplete per-class seed group")
        result = dict(environment=environment, method=method, observed_class=class_id, n_seeds=10)
        for metric in ["support", "recall"]:
            values = [r[metric] for r in records]
            available = all(v is not None for v in values)
            result[metric + "_mean"] = float(np.mean(values)) if available else None
            result[metric + "_sd"] = float(np.std(values, ddof=1)) if available else None
        class_means.append(result)
    output.mkdir(parents=True)
    for name, records in [
        ("per_class.csv", per_class),
        ("per_seed.csv", per_seed),
        ("method_means.csv", means),
        ("per_class_means.csv", class_means),
    ]:
        write_csv(output / name, records)
    receipt = {
        "status": "completed_descriptive_exploratory_analysis",
        "runs": 100,
        "window_rounds": 100000,
        "class_cells": len(per_class),
        "inferential_tests": 0,
        "scope": plan["scope"],
        "input_sha256": inputs,
        "output_sha256": {p.name: digest(p) for p in output.glob("*.csv")},
        "script_sha256": digest(__file__),
    }
    (output / "integrity.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "output": str(output)}))


def self_test():
    labels = np.array([0, 0, 1, 1, 1])
    reward = np.array([1, 0, 1, 1, 0])
    support, correct, recall, macro, micro = class_metrics(labels, reward, classes=2)
    assert support.tolist() == [2, 3] and correct.tolist() == [1, 2]
    np.testing.assert_allclose(recall, [0.5, 2 / 3])
    assert abs(macro - 7 / 12) < 1e-15 and micro == 0.6
    assert class_metrics(labels, reward, classes=3)[3] is None
    try:
        class_metrics(labels, np.full(5, 0.5), classes=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonbinary rewards accepted")
    print("Class-recall fixture, missing-class and invalid-reward checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/reference_v4_class_balance"
    )
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        analyze(args.output)

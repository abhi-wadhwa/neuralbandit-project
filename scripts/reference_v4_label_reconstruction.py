"""Validate label-only reconstruction without reading correctness outcomes."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from neuralbandit.data.manifests import array_sha256, file_sha256
from neuralbandit.environments.covtype_stream import CoverTypeEnvironment

ROOT = Path(__file__).resolve().parents[1]


def main():
    plan_path = ROOT / "artifacts/reference_v4_class_balance_plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["status"] == "exploratory_plan_before_class_specific_outcomes"
    raw_path = ROOT / "data/covtype/covtype_raw.npz"
    raw_hash = file_sha256(raw_path)
    with np.load(raw_path, allow_pickle=False) as arrays:
        labels = arrays["y"]
    records = []
    input_hashes = {
        raw_path.relative_to(ROOT).as_posix(): raw_hash,
        plan_path.relative_to(ROOT).as_posix(): file_sha256(plan_path),
    }
    manifests = list((ROOT / "runs/reference_v4").glob("*/manifest.json"))
    # Two actual worlds suffice to validate indexing without reading run outcomes.
    seen = set()
    for path in sorted(manifests):
        manifest = json.loads(path.read_text())
        world = manifest["environment_manifest"]
        key = world["seed"], world["family"]
        if key in seen:
            continue
        seen.add(key)
        assert world["dataset"]["array_file_sha256"] == raw_hash
        assert world["dataset"]["labels_sha256"] == array_sha256(labels)
        shuffle = np.random.default_rng(np.random.SeedSequence([world["shuffle_seed"], 202]))
        order = shuffle.permutation(np.arange(len(labels)))
        assert array_sha256(order) == world["stream_indices_sha256"]
        input_hashes[path.relative_to(ROOT).as_posix()] = file_sha256(path)
        for scenario in ["recorded_world", "controlled_drift_boundary_probe"]:
            test_world = copy.deepcopy(world)
            if scenario == "controlled_drift_boundary_probe":
                test_world["change_rounds"] = list(range(500000, test_world["horizon"], 500000))
            changes = np.array(test_world["change_rounds"], dtype=np.int64)
            environment = CoverTypeEnvironment.__new__(CoverTypeEnvironment)
            environment.horizon = test_world["horizon"]
            environment.start_offset = test_world["start_offset"]
            environment.stream_indices = order
            environment.changes = changes
            environment._labels = labels
            # Rewards in the unchanged source round() do not depend on context values.
            # A broadcast zero context avoids allocating/encoding all581012 rows.
            environment._encoded = np.broadcast_to(np.zeros(94, dtype=np.uint8), (len(labels), 94))
            rng = np.random.default_rng(920037)
            points = {
                0,
                environment.horizon - 1,
                *rng.integers(0, environment.horizon, size=512).tolist(),
            }
            wraps = np.arange(
                (len(labels) - environment.start_offset) % len(labels),
                environment.horizon,
                len(labels),
            )
            for boundary in [*changes, *wraps]:
                points.update(
                    int(boundary + offset)
                    for offset in [-1, 0, 1]
                    if 0 <= boundary + offset < environment.horizon
                )
            for t in sorted(points):
                row = order[(environment.start_offset + t) % len(order)]
                phase = sum(t >= boundary for boundary in changes)
                reconstructed = (int(labels[row]) + phase) % 7
                original = environment.round(t)
                assert reconstructed == int(original.expected_rewards.argmax())
                assert np.count_nonzero(original.expected_rewards) == 1
                assert original.expected_rewards[reconstructed] == 1
            records.append(
                {
                    "source_manifest": path.relative_to(ROOT).as_posix(),
                    "scenario": scenario,
                    "positions_checked": len(points),
                    "stream_permutation_sha256": array_sha256(order),
                    "exact_label_matches": True,
                }
            )
        if len(seen) == 2:
            break
    assert records
    receipt = {
        "status": "passed",
        "scope": "Label indexing only; no reward/correctness trajectories read, no neural learners run, no class-specific outcomes computed",
        "source_round_path": "Unchanged CoverTypeEnvironment.round with recorded label/order/offset parameters; dummy broadcast context storage because rewards do not depend on context values",
        "records": records,
        "input_sha256": input_hashes,
        "script_sha256": file_sha256(__file__),
        "limits": "Controlled drift probes test source indexing at future boundaries; they are not completed drift experiments. Final per-run analysis must verify each actual recorded manifest and checksum.",
    }
    output = ROOT / "artifacts/reference_v4_label_reconstruction_validation.json"
    if output.exists():
        raise FileExistsError("Do not overwrite the existing label-reconstruction receipt")
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "passed",
                "probe_records": len(records),
                "positions_checked": sum(r["positions_checked"] for r in records),
                "class_specific_outcomes_computed": False,
            }
        )
    )


if __name__ == "__main__":
    main()

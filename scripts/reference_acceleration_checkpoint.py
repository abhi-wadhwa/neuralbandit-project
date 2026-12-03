"""Validate isolated NB3 accelerated continuation from copied original checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from reference_acceleration_probe import (
    ORIGINAL_ACT,
    ORIGINAL_OBSERVE,
    optimized_act,
    optimized_observe,
)

from neuralbandit.agents.neuralbandit import NeuralBanditAgent
from neuralbandit.checkpoint import load_checkpoint
from neuralbandit.config import resolve_configs
from neuralbandit.runner import code_identity, execute_run, run_identity

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanitize(value):
    if isinstance(value, dict):
        return {
            k: sanitize(v)
            for k, v in value.items()
            if k not in {"elapsed_seconds", "peak_rss_bytes", "rounds_per_second"}
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/reference_acceleration_checkpoint"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh isolated output directory")
    args.output.mkdir(parents=True)
    identity = code_identity()
    selected = []
    for config in resolve_configs(ROOT / "configs/reference_v4.yaml"):
        if config["agent"]["label"] != "nb3":
            continue
        run_id = run_identity(config, identity["code_hash"])
        checkpoint = ROOT / "runs/reference_v4" / run_id / "checkpoint.pt"
        if checkpoint.is_file():
            selected.append((config, run_id, checkpoint))
        if len(selected) == args.count:
            break
    if not selected:
        raise ValueError("No actual checkpoint available yet")
    records = []
    for config, run_id, source in selected:
        copy = args.output / f"original-{run_id}.pt"
        shutil.copyfile(source, copy)
        before = load_checkpoint(copy)
        starts = before["completed_rounds"]
        results = {}
        durations = {}
        for kind, use_optimized in [("original", False), ("optimized", True)]:
            destination = args.output / kind / run_id
            destination.mkdir(parents=True)
            shutil.copyfile(copy, destination / "checkpoint.pt")
            NeuralBanditAgent.act = optimized_act if use_optimized else ORIGINAL_ACT
            NeuralBanditAgent.observe = optimized_observe if use_optimized else ORIGINAL_OBSERVE
            started = perf_counter()
            try:
                execute_run(config, args.output / kind, resume=True, stop_after=args.rounds)
            finally:
                NeuralBanditAgent.act = ORIGINAL_ACT
                NeuralBanditAgent.observe = ORIGINAL_OBSERVE
            durations[kind] = perf_counter() - started
            results[kind] = load_checkpoint(destination / "checkpoint.pt")
        assert sanitize(results["original"]) == sanitize(results["optimized"]), run_id
        records.append(
            {
                "run_id": run_id,
                "source_checkpoint_sha256": digest(copy),
                "start_round": starts,
                "continued_rounds": results["original"]["completed_rounds"] - starts,
                "all_scientific_state_and_metrics_bitwise_equal": True,
                "wall_seconds_including_environment_and_checkpoint_io": durations,
                "speedup": durations["original"] / durations["optimized"],
            }
        )
        print(json.dumps(records[-1]), flush=True)
    report = {
        "scope": "Isolated continuation validation; original running jobs were not modified",
        "source_hash": identity["code_hash"],
        "probe_script_sha256": digest(Path(__file__).with_name("reference_acceleration_probe.py")),
        "validation_script_sha256": digest(Path(__file__)),
        "records": records,
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

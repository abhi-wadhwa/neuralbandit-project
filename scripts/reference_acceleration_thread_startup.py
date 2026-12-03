"""Validate explicit single-thread BLAS startup against the existing environment.

All experiments use isolated output directories and the unchanged frozen source.
No live worker, dependency, or bound acceleration file is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
EXCLUDED_TIMING = {"elapsed_seconds", "peak_rss_bytes", "rounds_per_second"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_equal(left, right, location="checkpoint"):
    import numpy as np

    if isinstance(left, dict):
        a = {k for k in left if k not in EXCLUDED_TIMING}
        b = {k for k in right if k not in EXCLUDED_TIMING}
        if a != b:
            raise AssertionError(f"Different keys at {location}")
        for key in a:
            exact_equal(left[key], right[key], f"{location}.{key}")
    elif isinstance(left, np.ndarray):
        if not (
            isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and left.tobytes() == right.tobytes()
        ):
            raise AssertionError(f"Different array bits at {location}")
    elif isinstance(left, (tuple, list)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError(f"Different sequence at {location}")
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            exact_equal(a, b, f"{location}[{i}]")
    elif isinstance(left, (float, np.floating)):
        if struct.pack("!d", float(left)) != struct.pack("!d", float(right)):
            raise AssertionError(f"Different scalar bits at {location}")
    elif left != right:
        raise AssertionError(f"Different value at {location}")


def execute_cases(directory, mode):
    import gc

    import psutil
    import reference_acceleration_run as acceleration
    import reference_v4_study as reference
    from threadpoolctl import threadpool_info

    from neuralbandit.agents.neuralbandit import NeuralBanditAgent
    from neuralbandit.checkpoint import load_checkpoint
    from neuralbandit.runner import code_identity, execute_run, run_identity

    acceleration.verify_amendment()
    plan, configs = reference.checked_plan()
    cases = json.loads((directory / "cases.json").read_text())
    by_id = {run_identity(c, plan["code_hash"]): c for c in configs}
    process = psutil.Process()
    startup = {
        "threads": process.num_threads(),
        "rss_bytes": process.memory_info().rss,
        "private_commit_bytes": process.memory_info().private,
        "threadpools_before_execution": threadpool_info(),
        "environment": {key: os.environ.get(key) for key in THREAD_ENV},
    }
    NeuralBanditAgent.act = acceleration.shim.optimized_act
    NeuralBanditAgent.observe = acceleration.shim.optimized_observe
    records = []
    for case in cases:
        rid = case["run_id"]
        destination = directory / mode / rid
        destination.mkdir(parents=True)
        initial = directory / "copied_checkpoints" / f"{rid}.pt"
        if initial.exists():
            shutil.copyfile(initial, destination / "checkpoint.pt")
        result = execute_run(
            by_id[rid], directory / mode, resume=True, stop_after=case["continue_rounds"]
        )
        checkpoint = load_checkpoint(destination / "checkpoint.pt")
        records.append(
            {
                **case,
                "completed_rounds": checkpoint["completed_rounds"],
                "checkpoint_sha256": sha(destination / "checkpoint.pt"),
                "status": result["status"],
            }
        )
        del checkpoint
        gc.collect()
    acceleration.verify_amendment()
    (directory / f"{mode}.json").write_text(
        json.dumps(
            {"startup": startup, "records": records, "source_hash": code_identity()["code_hash"]},
            indent=2,
        )
        + "\n"
    )


def compare(directory):
    import gc

    import reference_acceleration_run as acceleration
    import reference_v4_study as reference

    from neuralbandit.checkpoint import load_checkpoint

    reports = {
        mode: json.loads((directory / f"{mode}.json").read_text())
        for mode in ("inherited", "single_thread")
    }
    cases = json.loads((directory / "cases.json").read_text())
    records = []
    for case in cases:
        rid = case["run_id"]
        left = load_checkpoint(directory / "inherited" / rid / "checkpoint.pt")
        right = load_checkpoint(directory / "single_thread" / rid / "checkpoint.pt")
        exact_equal(left, right)
        if left["completed_rounds"] != case["start_round"] + case["continue_rounds"]:
            raise AssertionError("The requested continuation was not completed")
        records.append({**case, "all_scientific_checkpoint_fields_bitwise_equal": True})
        del left, right
        gc.collect()
    receipt = {
        "kind": "pre_import_numerical_thread_environment_equivalence",
        "status": "passed",
        "at_utc": datetime.now(UTC).isoformat(),
        "source_hash": reports["inherited"]["source_hash"],
        "original_execution_amendment_sha256": sha(acceleration.AMENDMENT),
        "frozen_plan_sha256": sha(reference.PLAN),
        "validation_script_sha256": sha(Path(__file__)),
        "proposed_pre_import_environment": THREAD_ENV,
        "excluded_timing_fields": sorted(EXCLUDED_TIMING),
        "records": records,
        "observed_startup": {mode: value["startup"] for mode, value in reports.items()},
        "scope": "Two actual copied NB3 checkpoints continued 2000 rounds, plus 1000 fresh rounds for each other frozen method. Exact comparison includes all checkpoint state and recorded scientific metrics; it does not compare all 250 million planned rounds.",
    }
    (directory / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "passed",
                "cases": len(records),
                "receipt": str(directory / "validation.json"),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", choices=["inherited", "single_thread", "compare"])
    args = parser.parse_args()
    if args.child == "compare":
        compare(args.output)
        return
    if args.child:
        execute_cases(args.output, args.child)
        return
    if args.output.exists():
        raise FileExistsError("Use a fresh isolated validation directory")
    args.output.mkdir(parents=True)
    copies = args.output / "copied_checkpoints"
    copies.mkdir()
    plan = json.loads((ROOT / "artifacts/reference_v4_plan.json").read_text())
    cases, fresh_methods = [], set()
    for expected in plan["expected"]:
        rid = expected["run_id"]
        source = ROOT / "runs/reference_v4" / rid
        summary = (
            json.loads((source / "summary.json").read_text())
            if (source / "summary.json").exists()
            else {}
        )
        if expected["method"] == "nb3":
            if (
                len(cases) >= 2
                or summary.get("status") != "running"
                or not (source / "checkpoint.pt").exists()
            ):
                continue
            # Atomic source checkpoints are trusted local outputs. Record exact
            # copied bytes first; the child resolves and verifies their identity.
            shutil.copyfile(source / "checkpoint.pt", copies / f"{rid}.pt")
            cases.append(
                {
                    **expected,
                    "start_round": None,
                    "continue_rounds": 2000,
                    "source_checkpoint_sha256": sha(copies / f"{rid}.pt"),
                }
            )
        elif expected["method"] not in fresh_methods:
            fresh_methods.add(expected["method"])
            cases.append({**expected, "start_round": 0, "continue_rounds": 1000})
    if sum(c["method"] == "nb3" for c in cases) != 2 or len(cases) != 6:
        raise ValueError("Need two running NB3 checkpoints and all four other frozen methods")
    # Tiny metadata subprocess keeps numerical-library import memory out of this
    # orchestration process while the actual validation runs sequentially.
    metadata_code = "import json,sys;from pathlib import Path;from neuralbandit.checkpoint import load_checkpoint;d=Path(sys.argv[1]);p=d/'cases.json';c=json.loads(p.read_text());[(x.update(start_round=load_checkpoint(d/'copied_checkpoints'/(x['run_id']+'.pt'))['completed_rounds'])) for x in c if x['start_round'] is None];p.write_text(json.dumps(c,indent=2))"
    (args.output / "cases.json").write_text(json.dumps(cases, indent=2))
    subprocess.run([sys.executable, "-c", metadata_code, str(args.output)], check=True, cwd=ROOT)
    for mode in ("inherited", "single_thread", "compare"):
        environment = os.environ.copy()
        if mode != "inherited":
            environment.update(THREAD_ENV)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--output",
                str(args.output),
                "--child",
                mode,
            ],
            env=environment,
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()

"""Resume the full frozen reference matrix with separately verified NB3 execution.

The scientific package/configuration/plan remain unchanged. This execution-only
amendment binds the optional shim and equivalence records. No method is retuned.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import psutil
import reference_acceleration_probe as shim
import reference_v4_study as reference

import neuralbandit.runner as runner
from neuralbandit.agents.neuralbandit import NeuralBanditAgent
from neuralbandit.checkpoint import load_checkpoint, write_json

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT = ROOT / "artifacts/reference_v4_execution_amendment.json"
ORIGINAL_EXECUTE_RUN = runner.execute_run
VALIDATION = ROOT / "runs/reference_acceleration_checkpoint/validation.json"
TESTS = ROOT / "runs/reference_acceleration_tests/result.json"


def stamp():
    return datetime.now(UTC).isoformat()


def verify_amendment():
    amendment = json.loads(AMENDMENT.read_text())
    for name, value in amendment["bound_files"].items():
        if reference.sha(ROOT / name) != value:
            raise ValueError(f"Execution amendment input changed: {name}")
    if runner.code_identity()["code_hash"] != amendment["scientific_source_hash"]:
        raise ValueError("Scientific package changed")
    return amendment


def accelerated_execute_run(config, output, resume=False, stop_after=None, identity=None):
    amendment = verify_amendment()
    if config["agent"]["name"] != "neuralbandit3":
        return ORIGINAL_EXECUTE_RUN(config, output, resume, stop_after, identity)
    identity = identity or runner.code_identity()
    rid = runner.run_identity(config, identity["code_hash"])
    directory = Path(output) / rid
    summary_path = directory / "summary.json"
    if summary_path.exists() and json.loads(summary_path.read_text()).get("status") == "completed":
        return ORIGINAL_EXECUTE_RUN(config, output, resume, stop_after, identity)
    checkpoint_path = directory / "checkpoint.pt"
    initial_round = (
        load_checkpoint(checkpoint_path)["completed_rounds"] if checkpoint_path.exists() else 0
    )
    prior = directory / "execution_provenance.json"
    history = json.loads(prior.read_text())["segments"] if prior.exists() else []
    segment = {
        "backend": amendment["backend"],
        "amendment_sha256": reference.sha(AMENDMENT),
        "resumed_at_round": initial_round,
        "started_at_utc": stamp(),
    }
    history.append(segment)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(prior, {"run_id": rid, "segments": history})
    NeuralBanditAgent.act = shim.optimized_act
    NeuralBanditAgent.observe = shim.optimized_observe
    try:
        result = ORIGINAL_EXECUTE_RUN(config, output, resume, stop_after, identity)
    finally:
        NeuralBanditAgent.act = shim.ORIGINAL_ACT
        NeuralBanditAgent.observe = shim.ORIGINAL_OBSERVE
    verify_amendment()
    segment.update(
        completed_at_utc=stamp(),
        completed_rounds=result["completed_rounds"],
        status=result["status"],
    )
    write_json(prior, {"run_id": rid, "segments": history})
    return result


def switch_from_original():
    if AMENDMENT.exists():
        raise FileExistsError("Execution amendment already exists; use resume")
    plan, _ = reference.checked_plan()
    validation = json.loads(VALIDATION.read_text())
    tests = json.loads(TESTS.read_text())
    shim_sha = reference.sha(Path(shim.__file__))
    if validation["probe_script_sha256"] != shim_sha or tests["shim_sha256"] != shim_sha:
        raise ValueError("Equivalence checks do not bind this shim")
    if validation["source_hash"] != plan["code_hash"]:
        raise ValueError("Checkpoint validation used a different scientific package")
    if len(validation["records"]) < 2 or not all(
        r["all_scientific_state_and_metrics_bitwise_equal"] and r["continued_rounds"] >= 10000
        for r in validation["records"]
    ):
        raise ValueError("Actual-checkpoint equivalence gate failed")
    if {t["agent"] for t in tests["tests"]} != {"neuralbandit2", "neuralbandit3"} or not all(
        t["bitwise_equal"] for t in tests["tests"]
    ):
        raise ValueError("Selected-model / checkpoint-restore tests missing")
    process_bytes = (ROOT / "artifacts/reference_v4_process.json").read_bytes()
    process_encoding = (
        "utf-16" if process_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    )
    process_record = json.loads(process_bytes.decode(process_encoding))
    parent = psutil.Process(process_record["pid"])
    command = parent.cmdline()
    if "reference_v4_study.py" not in " ".join(command) or "run" not in command:
        raise ValueError("Recorded PID is not the original reference launcher")
    children = parent.children(recursive=True)
    verified = [
        {"pid": p.pid, "parent_pid": p.ppid(), "created": p.create_time(), "command": p.cmdline()}
        for p in [parent, *children]
    ]
    # Preserve a recoverable atomic checkpoint for every started reference run.
    backup = ROOT / "runs/reference_acceleration_switch_backup"
    backup.mkdir(exist_ok=False)
    checkpoints = []
    for expected in plan["expected"]:
        cp = reference.OUTPUT / expected["run_id"] / "checkpoint.pt"
        if cp.exists():
            copy = backup / (expected["run_id"] + ".pt")
            shutil.copyfile(cp, copy)
            saved = load_checkpoint(copy)
            if (
                saved["code_hash"] != plan["code_hash"]
                or saved["config_hash"] != expected["config_hash"]
            ):
                raise ValueError("Checkpoint differs from immutable scientific plan")
            checkpoints.append(
                {
                    "run_id": expected["run_id"],
                    "backup_sha256": reference.sha(copy),
                    "backup_round": saved["completed_rounds"],
                }
            )
    # Terminate only the verified original process tree, leaf-first.
    for process in reversed(children):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    try:
        parent.terminate()
    except psutil.NoSuchProcess:
        pass
    _, alive = psutil.wait_procs([*children, parent], timeout=10)
    if alive:
        raise RuntimeError(f"Old reference writers remain alive: {[p.pid for p in alive]}")
    for item in checkpoints:
        cp = reference.OUTPUT / item["run_id"] / "checkpoint.pt"
        try:
            saved = load_checkpoint(cp)
        except Exception as error:
            raise RuntimeError(
                f"Atomic checkpoint validation failed; preserved backup at {backup}"
            ) from error
        item.update(
            resume_round=saved["completed_rounds"], resume_checkpoint_sha256=reference.sha(cp)
        )
    published_validation = ROOT / "artifacts/reference_acceleration_checkpoint_validation.json"
    published_tests = ROOT / "artifacts/reference_acceleration_tests.json"
    shutil.copyfile(VALIDATION, published_validation)
    shutil.copyfile(TESTS, published_tests)
    bound = [
        Path(__file__),
        Path(shim.__file__),
        ROOT / "scripts/reference_acceleration_checkpoint.py",
        ROOT / "scripts/reference_acceleration_tests.py",
        reference.PLAN,
        published_validation,
        published_tests,
    ]
    write_json(
        AMENDMENT,
        {
            "kind": "execution_only_amendment_no_scientific_intervention_or_retuning",
            "backend": "nb3_equivalent_batched_numpy_v1",
            "declared_at_utc": stamp(),
            "scientific_source_hash": plan["code_hash"],
            "original_plan_unchanged": True,
            "scope": "NB3 selected-action/member prediction and batched selector arithmetic; all original network updates and other methods unchanged",
            "bound_files": {p.relative_to(ROOT).as_posix(): reference.sha(p) for p in bound},
            "verified_stopped_process_tree": verified,
            "checkpoint_transition": checkpoints,
            "timing_caveat": "Runs may include both original and accelerated segments; elapsed time is descriptive and not a matched backend benchmark",
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["switch", "resume", "verify"])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.command == "switch":
        switch_from_original()
    amendment = verify_amendment()
    plan, configs = reference.checked_plan()
    if args.command == "verify":
        print(
            json.dumps(
                {"status": "verified", "backend": amendment["backend"], "runs": plan["runs"]}
            )
        )
        return
    write_json(
        ROOT / "artifacts/reference_acceleration_process.json",
        {
            "pid": os.getpid(),
            "workers": args.jobs,
            "started_at_utc": stamp(),
            "amendment": str(AMENDMENT.relative_to(ROOT)),
            "status": "running",
        },
    )
    runner.execute_run = accelerated_execute_run
    try:
        runner.execute_sweep(configs, reference.OUTPUT, jobs=args.jobs, resume=True)
    finally:
        runner.execute_run = ORIGINAL_EXECUTE_RUN
    verify_amendment()
    reference.analyze(ROOT / "artifacts/reference_v4_analysis")
    write_json(
        ROOT / "artifacts/reference_acceleration_completion.json",
        {
            "status": "completed_and_analyzed",
            "completed_at_utc": stamp(),
            "amendment_sha256": reference.sha(AMENDMENT),
            "runs": plan["runs"],
            "rounds": plan["total_rounds"],
        },
    )


if __name__ == "__main__":
    main()

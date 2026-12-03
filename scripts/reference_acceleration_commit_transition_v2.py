"""Resize the frozen pool under an explicit direct-commit resource budget.

The default is a read-only inspection. --execute preserves valid checkpoints,
stops the verified process tree, then resumes the same amended launcher. It
never edits the scientific plan, source, backend, or dependency environment.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import reference_acceleration_run as accelerated
import reference_v4_study as reference
from reference_acceleration_recovery_observe import windows_memory

from neuralbandit.checkpoint import load_checkpoint, write_json

ROOT = reference.ROOT
LAUNCHER = ROOT / "scripts/reference_acceleration_run.py"
PROCESS_RECORD = ROOT / "artifacts/reference_acceleration_process.json"


def stamp():
    return datetime.now(UTC).isoformat()


def is_launcher(command):
    """Require the exact local script, not a substring in an unrelated command."""
    return any(
        Path(value).is_absolute() and Path(value).resolve() == LAUNCHER.resolve()
        for value in command
    ) and any(value in ("switch", "resume") for value in command)


def describe(process):
    memory = process.memory_info()
    return {
        "pid": process.pid,
        "parent_pid": process.ppid(),
        "created": process.create_time(),
        "command": process.cmdline(),
        "rss_bytes": memory.rss,
        "peak_working_set_bytes": getattr(memory, "peak_wset", memory.rss),
    }


def verified_tree(record):
    coordinator = psutil.Process(record["pid"])
    if not is_launcher(coordinator.cmdline()):
        raise ValueError("Current coordinator is not the exact reference launcher")
    started = datetime.fromisoformat(record["started_at_utc"]).timestamp()
    if abs(coordinator.create_time() - started) > 15:
        raise ValueError("Coordinator creation time differs from process receipt")
    descendants = coordinator.children(recursive=True)
    workers = []
    for process in descendants:
        command = process.cmdline()
        if process.ppid() != coordinator.pid or not any(
            f"spawn_main(parent_pid={coordinator.pid}," in item for item in command
        ):
            raise ValueError(f"Unexpected reference descendant: {describe(process)}")
        workers.append(process)
    if len(workers) != record["workers"] and not (record["workers"] == 1 and not workers):
        raise ValueError("Live worker count differs from process receipt")
    # Windows venv executables can leave a thin parent with this same command.
    parents = []
    parent = coordinator.parent()
    while parent is not None and is_launcher(parent.cmdline()):
        parents.append(parent)
        parent = parent.parent()
    return coordinator, workers, parents


def memory_gate(observation, coordinator, workers, jobs):
    samples = observation["observations"]
    if (
        observation["coordinator"] != coordinator.pid
        or abs(observation["coordinator_created"] - coordinator.create_time()) > 0.01
    ):
        raise ValueError("Resource observation describes a different process")
    first, last = [datetime.fromisoformat(samples[i]["at_utc"]) for i in (0, -1)]
    if len(samples) < 10 or (last - first).total_seconds() < 45:
        raise ValueError("Require sustained direct commit observations")
    if (datetime.now(UTC) - last).total_seconds() > 180:
        raise ValueError("Resource observation is stale")
    fresh = windows_memory()
    minimum_commit = min(
        fresh["commit_headroom_bytes"], min(r["commit_headroom_bytes"] for r in samples)
    )
    minimum_physical = min(
        fresh["available_physical_bytes"], min(r["available_physical_bytes"] for r in samples)
    )
    releasable = sum(p.memory_info().private for p in [*workers, coordinator])
    allowance = jobs * 500 * 2**20 + 64 * 2**20
    projected = minimum_commit + releasable - allowance
    return {
        "passed": jobs in (4, 5, 6) and minimum_commit >= 4 * 2**30 and projected >= 2 * 2**30,
        "minimum_commit_headroom_bytes": minimum_commit,
        "minimum_available_physical_bytes": minimum_physical,
        "releasable_private_commit_bytes": releasable,
        "startup_commit_allowance_bytes": allowance,
        "projected_post_start_commit_headroom_bytes": projected,
        "minimum_projected_commit_reserve_bytes": 2 * 2**30,
        "stop_commit_headroom_floor_bytes": 2**30,
        "proposed_workers": jobs,
        "operating_rule_amendment": "Four to six BelowNormal workers, validated single-thread startup, at least4GiB sustained/fresh direct commit headroom and at least2GiB projected post-start commit reserve. Physical availability is a performance metric; transient paging is permitted. Stop only the verified reference pool if commit headroom falls below1GiB or execution errors occur. Scientific code, configuration, RNG, horizon and cohort are unchanged.",
    }


def checkpoint_record(plan, expected, path):
    saved = load_checkpoint(path)
    if (
        saved["code_hash"] != plan["code_hash"]
        or saved["config_hash"] != expected["config_hash"]
        or not 0 <= saved["completed_rounds"] <= plan["horizon"]
        or len(saved["rewards"]) != saved["completed_rounds"]
        or len(saved["regrets"]) != saved["completed_rounds"]
    ):
        raise ValueError(f"Checkpoint differs from frozen plan: {path}")
    result = {
        "run_id": expected["run_id"],
        "rounds": saved["completed_rounds"],
        "sha256": reference.sha(path),
    }
    del saved
    gc.collect()
    return result


def validated_thread_environment(path, plan):
    receipt = json.loads(path.read_text())
    expected = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    records = receipt["records"]
    if (
        receipt["status"] != "passed"
        or receipt["source_hash"] != plan["code_hash"]
        or receipt["original_execution_amendment_sha256"] != reference.sha(accelerated.AMENDMENT)
        or receipt["frozen_plan_sha256"] != reference.sha(reference.PLAN)
        or receipt["validation_script_sha256"]
        != reference.sha(ROOT / "scripts/reference_acceleration_thread_startup.py")
        or receipt["proposed_pre_import_environment"] != expected
        or len(records) != 6
        or {r["method"] for r in records} != set(plan["methods"])
        or not all(r["all_scientific_checkpoint_fields_bitwise_equal"] for r in records)
        or sum(r["method"] == "nb3" and r["continue_rounds"] >= 2000 for r in records) != 2
    ):
        raise ValueError("Startup environment lacks the required exact-equivalence evidence")
    return {
        "environment": expected,
        "validation_receipt": str(path),
        "validation_sha256": reference.sha(path),
        "validation_script_sha256": receipt["validation_script_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(4, 7), required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thread-startup-validation", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing transition audit receipts")
    accelerated.verify_amendment()
    plan, _ = reference.checked_plan()
    record = json.loads(PROCESS_RECORD.read_text())
    coordinator, workers, parents = verified_tree(record)
    observation = json.loads(args.observation.read_text())
    gate = memory_gate(observation, coordinator, workers, args.jobs)
    startup = (
        validated_thread_environment(args.thread_startup_validation, plan)
        if args.thread_startup_validation
        else None
    )
    ordered = [*workers, coordinator, *parents]
    receipt = {
        "kind": "operational_worker_count_transition_no_scientific_change",
        "at_utc": stamp(),
        "status": "inspection_only",
        "source_hash": plan["code_hash"],
        "plan_sha256": reference.sha(reference.PLAN),
        "amendment_sha256": reference.sha(accelerated.AMENDMENT),
        "old_process_record": record,
        "verified_stop_order": [describe(p) for p in ordered],
        "observation_sha256": reference.sha(args.observation),
        "memory_gate": gate,
        "operational_memory_model": "direct_commit_budget_v2",
        "resource_observer_script": "scripts/reference_acceleration_recovery_observe.py",
        "resource_observer_script_sha256": reference.sha(
            ROOT / "scripts/reference_acceleration_recovery_observe.py"
        ),
        "validated_startup_environment": startup,
    }
    write_json(args.output, receipt)
    if not args.execute:
        print(json.dumps(receipt))
        return
    if not gate["passed"]:
        raise RuntimeError("Insufficient sustained physical memory for proposed startup")
    if args.jobs == record["workers"] and startup is None:
        raise ValueError("No concurrency change requested")
    tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = ROOT / "runs" / f"reference_acceleration_transition_backup_{tag}"
    backup.mkdir(exist_ok=False)
    receipt["checkpoint_backups"] = []
    for expected in plan["expected"]:
        source = reference.OUTPUT / expected["run_id"] / "checkpoint.pt"
        if source.exists():
            copied = backup / f"{expected['run_id']}.pt"
            shutil.copyfile(source, copied)
            receipt["checkpoint_backups"].append(checkpoint_record(plan, expected, copied))
    receipt.update(status="checkpoints_preserved_before_stop", backup_directory=str(backup))
    write_json(args.output, receipt)
    # Revalidate parentage immediately before stopping. psutil retains creation
    # times and guards against PID reuse in terminate(). No broad name matching.
    live_coordinator, live_workers, live_parents = verified_tree(record)
    if [p.pid for p in [*live_workers, live_coordinator, *live_parents]] != [
        p.pid for p in ordered
    ]:
        raise RuntimeError("Process tree changed while preserving checkpoints")
    receipt["memory_gate_immediately_before_stop"] = memory_gate(
        observation, live_coordinator, live_workers, args.jobs
    )
    write_json(args.output, receipt)
    if not receipt["memory_gate_immediately_before_stop"]["passed"]:
        raise RuntimeError("Available memory declined; keep the existing pool alive")
    for process in ordered:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(ordered, timeout=10)
    if alive:
        raise RuntimeError(f"Old reference writers remain: {[p.pid for p in alive]}")
    receipt.update(status="verified_tree_stopped", stopped_at_utc=stamp())
    write_json(args.output, receipt)
    receipt["resume_checkpoints"] = []
    for expected in plan["expected"]:
        path = reference.OUTPUT / expected["run_id"] / "checkpoint.pt"
        if path.exists():
            receipt["resume_checkpoints"].append(checkpoint_record(plan, expected, path))
    accelerated.verify_amendment()
    reference.checked_plan()
    stdout_path = ROOT / "artifacts" / f"reference_acceleration_{tag}.stdout.log"
    stderr_path = ROOT / "artifacts" / f"reference_acceleration_{tag}.stderr.log"
    command = [
        str(ROOT / ".venv/Scripts/python.exe"),
        str(LAUNCHER),
        "resume",
        "--jobs",
        str(args.jobs),
    ]
    environment = os.environ.copy()
    if startup is not None:
        environment.update(startup["environment"])
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=environment,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    receipt.update(
        status="new_launcher_started",
        launched_pid=child.pid,
        command=command,
        stdout=str(stdout_path.relative_to(ROOT)),
        stderr=str(stderr_path.relative_to(ROOT)),
    )
    write_json(args.output, receipt)
    for _ in range(60):
        latest = json.loads(PROCESS_RECORD.read_text())
        if latest["pid"] != record["pid"] and latest["workers"] == args.jobs:
            new_coordinator = psutil.Process(latest["pid"])
            if is_launcher(new_coordinator.cmdline()):
                priorities = []
                old_priority = int(new_coordinator.nice())
                new_coordinator.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                priorities.append(
                    {
                        "pid": new_coordinator.pid,
                        "before": old_priority,
                        "after": int(new_coordinator.nice()),
                        "is_coordinator": True,
                    }
                )
                deadline = time.monotonic() + 20
                while len(new_coordinator.children()) != args.jobs and time.monotonic() < deadline:
                    time.sleep(0.2)
                _, new_workers, _ = verified_tree(latest)
                for worker in new_workers:
                    old_priority = int(worker.nice())
                    worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    priorities.append(
                        {
                            "pid": worker.pid,
                            "before": old_priority,
                            "after": int(worker.nice()),
                            "is_coordinator": False,
                        }
                    )
                receipt["operational_priorities"] = priorities
                if startup is not None:
                    observed = new_coordinator.environ()
                    if any(observed.get(k) != v for k, v in startup["environment"].items()):
                        raise RuntimeError(
                            "New coordinator did not inherit the validated environment"
                        )
                    environment_receipt = (
                        ROOT / "artifacts" / f"reference_execution_environment_{tag}.json"
                    )
                    write_json(
                        environment_receipt,
                        {
                            "kind": "validated_pre_import_single_thread_environment",
                            "applied_at_utc": stamp(),
                            "coordinator_pid": latest["pid"],
                            "scientific_source_hash": plan["code_hash"],
                            "original_execution_amendment_sha256": reference.sha(
                                accelerated.AMENDMENT
                            ),
                            "transition_receipt": str(args.output),
                            **startup,
                        },
                    )
                    receipt["execution_environment_receipt"] = str(
                        environment_receipt.relative_to(ROOT)
                    )
                receipt.update(status="resumed", new_process_record=latest, resumed_at_utc=stamp())
                write_json(args.output, receipt)
                print(
                    json.dumps(
                        {
                            k: receipt[k]
                            for k in ("status", "new_process_record", "stdout", "stderr")
                        }
                    )
                )
                return
        if child.poll() is not None:
            raise RuntimeError(f"New launcher exited: inspect {stderr_path}")
        time.sleep(0.5)
    raise RuntimeError("New coordinator receipt not observed; inspect process tree before retrying")


if __name__ == "__main__":
    main()

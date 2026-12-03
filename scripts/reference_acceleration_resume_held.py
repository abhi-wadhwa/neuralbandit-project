"""Resume the documented reference resource hold after physical/commit recovery."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
from reference_acceleration_recovery_observe import windows_memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-worker-paging-budget", action="store_true")
    args = parser.parse_args()
    if args.single_worker_paging_budget and args.jobs != 1:
        parser.error("The measured low-resource operating rule is limited to one worker")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import reference_acceleration_transition as t

    from neuralbandit.checkpoint import write_json

    if args.output.exists():
        raise FileExistsError("Preserve prior restart receipts")
    hold_path = t.ROOT / "artifacts/reference_acceleration_20261203T0912_resource_hold.json"
    hold = json.loads(hold_path.read_text())
    if hold["status"] != "reference_pool_stopped_for_resource_recovery":
        raise ValueError("Reference hold was not completed")
    t.accelerated.verify_amendment()
    plan, _ = t.reference.checked_plan()
    if hold["source_hash"] != plan["code_hash"] or hold["amendment_sha256"] != t.reference.sha(
        t.accelerated.AMENDMENT
    ):
        raise ValueError("Held experiment identities changed")
    # No second pool is allowed; never terminate an unrelated process here.
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = process.info["cmdline"] or []
            # Pure lexical comparison avoids resolving unrelated named-pipe
            # arguments that can appear in another application's command line.
            exact_script = any(
                os.path.normcase(os.path.normpath(value))
                == os.path.normcase(os.path.normpath(str(t.LAUNCHER)))
                for value in command
            )
            if exact_script and any(mode in command for mode in ("switch", "resume")):
                raise RuntimeError(f"A reference launcher is already alive: {process.pid}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    observation = json.loads(args.observation.read_text())
    rows = observation["observations"]
    first, last = [datetime.fromisoformat(rows[i]["at_utc"]) for i in (0, -1)]
    if (
        len(rows) < 10
        or (last - first).total_seconds() < 45
        or (datetime.now(UTC) - last).total_seconds() > 180
    ):
        raise ValueError("Need fresh sustained Windows physical and commit observations")
    if (
        observation["coordinator"] != hold["old_process_record"]["pid"]
        or not observation["coordinator_stopped"]
    ):
        raise ValueError("Resource receipt does not describe the held pool")
    fresh = windows_memory()
    minimum = {
        key: min(fresh[key], min(row[key] for row in rows))
        for key in ("available_physical_bytes", "commit_headroom_bytes")
    }
    allowance = args.jobs * 500 * 2**20
    reserve = (64 if args.single_worker_paging_budget else 256) * 2**20
    required = {
        "available_physical_bytes": 0 if args.single_worker_paging_budget else allowance + reserve,
        "commit_headroom_bytes": max(allowance + reserve, 3 * 2**30)
        if args.single_worker_paging_budget
        else allowance + reserve,
    }
    gate = {
        "passed": all(minimum[key] >= value for key, value in required.items()),
        "minimum_observed": minimum,
        "startup_allowance_bytes": allowance,
        "minimum_reserve_bytes": reserve,
        "workers": args.jobs,
        "required_headroom": required,
        "operating_rule_amendment": (
            "One BelowNormal worker only, with at least 3 GiB direct Windows commit headroom. Prior measured steady RSS was about 150-250 MiB and initialization peaked below 465 MiB. Physical availability is monitored as a performance constraint; transient startup paging is allowed under recovered commit headroom. This explicitly replaces the earlier physical-reserve veto for the monitored single-worker restart. Stop the verified worker if commit headroom falls below 1 GiB or actual execution errors occur; no user applications or scientific settings change."
            if args.single_worker_paging_budget
            else None
        ),
    }
    if not gate["passed"]:
        raise RuntimeError(f"Physical/commit recovery insufficient: {gate}")
    startup = t.validated_thread_environment(
        Path("artifacts/reference_acceleration_thread_startup_validation.json"), plan
    )
    checkpoints = []
    held = {r["run_id"]: r for r in hold["resume_checkpoints"]}
    for expected in plan["expected"]:
        cp = t.reference.OUTPUT / expected["run_id"] / "checkpoint.pt"
        if cp.exists():
            saved = t.checkpoint_record(plan, expected, cp)
            if saved != held.get(expected["run_id"]):
                raise ValueError("Checkpoint changed while the reference pool was held")
            checkpoints.append(saved)
    tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "kind": "resource_recovery_resume_no_scientific_change",
        "status": "validated_before_resume",
        "at_utc": t.stamp(),
        "source_hash": plan["code_hash"],
        "plan_sha256": t.reference.sha(t.reference.PLAN),
        "amendment_sha256": t.reference.sha(t.accelerated.AMENDMENT),
        "old_process_record": hold["old_process_record"],
        "verified_stop_order": hold["verified_stop_order"],
        "checkpoint_backups": hold["checkpoint_backups"],
        "resume_checkpoints": checkpoints,
        "temporary_resource_hold_receipt": str(hold_path.relative_to(t.ROOT)),
        "temporary_resource_hold_sha256": t.reference.sha(hold_path),
        "observation_sha256": t.reference.sha(args.observation),
        "resource_observer_script": "scripts/reference_acceleration_recovery_observe.py",
        "resource_observer_script_sha256": t.reference.sha(
            t.ROOT / "scripts/reference_acceleration_recovery_observe.py"
        ),
        "memory_gate": gate,
        "validated_startup_environment": startup,
    }
    write_json(args.output, receipt)
    fresh = windows_memory()
    receipt["memory_gate_immediately_before_resume"] = {
        **gate,
        "fresh_before_resume": fresh,
        "passed": all(fresh[key] >= value for key, value in required.items()),
    }
    if not receipt["memory_gate_immediately_before_resume"]["passed"]:
        write_json(args.output, receipt)
        raise RuntimeError("Memory declined before resume; the pool remains held")
    stdout = t.ROOT / "artifacts" / f"reference_acceleration_{tag}.stdout.log"
    stderr = t.ROOT / "artifacts" / f"reference_acceleration_{tag}.stderr.log"
    command = [
        str(t.ROOT / ".venv/Scripts/python.exe"),
        str(t.LAUNCHER),
        "resume",
        "--jobs",
        str(args.jobs),
    ]
    with stdout.open("xb") as out, stderr.open("xb") as err:
        child = subprocess.Popen(
            command,
            cwd=t.ROOT,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    receipt.update(
        status="new_launcher_started",
        launched_pid=child.pid,
        command=command,
        stdout=str(stdout.relative_to(t.ROOT)),
        stderr=str(stderr.relative_to(t.ROOT)),
    )
    write_json(args.output, receipt)
    for _ in range(60):
        record = json.loads(t.PROCESS_RECORD.read_text())
        if record["pid"] != hold["old_process_record"]["pid"] and record["workers"] == args.jobs:
            process = psutil.Process(record["pid"])
            if t.is_launcher(process.cmdline()):
                if args.single_worker_paging_budget:
                    prior_priority = int(process.nice())
                    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    receipt["operational_priority"] = {
                        "pid": process.pid,
                        "before": prior_priority,
                        "after": int(process.nice()),
                        "reason": "Keep foreground user applications responsive under measured memory pressure",
                    }
                actual = process.environ()
                if any(actual.get(k) != v for k, v in startup["environment"].items()):
                    raise ValueError("Resumed process did not inherit validated startup settings")
                environment_path = (
                    t.ROOT / "artifacts" / f"reference_execution_environment_{tag}.json"
                )
                write_json(
                    environment_path,
                    {
                        "kind": "validated_pre_import_single_thread_environment",
                        "applied_at_utc": t.stamp(),
                        "coordinator_pid": process.pid,
                        "scientific_source_hash": plan["code_hash"],
                        "original_execution_amendment_sha256": t.reference.sha(
                            t.accelerated.AMENDMENT
                        ),
                        "transition_receipt": str(args.output),
                        **startup,
                    },
                )
                receipt.update(
                    status="resumed",
                    new_process_record=record,
                    resumed_at_utc=t.stamp(),
                    execution_environment_receipt=str(environment_path.relative_to(t.ROOT)),
                )
                write_json(args.output, receipt)
                print(
                    json.dumps(
                        {
                            "status": "resumed",
                            "process_record": record,
                            "stdout": receipt["stdout"],
                            "stderr": receipt["stderr"],
                        }
                    )
                )
                return
        if child.poll() is not None:
            raise RuntimeError(f"Resume failed; inspect {stderr}")
        time.sleep(0.5)
    raise RuntimeError("No fresh process receipt; inspect before attempting another launch")


if __name__ == "__main__":
    main()

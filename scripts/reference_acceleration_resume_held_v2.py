"""Resume a held four-to-six-worker pool under the validated direct-commit budget.

This separate operational helper preserves the original single-worker helper.
It never changes scientific code, configuration, checkpoints, or numerical settings.
"""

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
    parser.add_argument("--jobs", type=int, choices=range(4, 7), required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hold", type=Path, required=True)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import reference_acceleration_commit_transition_v2 as t

    from neuralbandit.checkpoint import write_json

    if args.output.exists():
        raise FileExistsError("Preserve prior restart receipts")
    hold_path = args.hold.resolve()
    hold_path.relative_to(t.ROOT)
    hold = json.loads(hold_path.read_text())
    if hold["status"] != "reference_pool_stopped_for_resource_recovery":
        raise ValueError("Reference hold was not completed")
    t.accelerated.verify_amendment()
    plan, _ = t.reference.checked_plan()
    if (hold["source_hash"] != plan["code_hash"]
        or hold["plan_sha256"] != t.reference.sha(t.reference.PLAN)
        or hold["amendment_sha256"] != t.reference.sha(t.accelerated.AMENDMENT)):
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
    allowance = args.jobs * 500 * 2**20 + 64 * 2**20
    reserve = 2 * 2**30
    required = {
        "available_physical_bytes": 0,
        "commit_headroom_bytes": max(4 * 2**30, allowance + reserve),
    }
    gate = {
        "passed": minimum["commit_headroom_bytes"] >= required["commit_headroom_bytes"],
        "minimum_commit_headroom_bytes": minimum["commit_headroom_bytes"],
        "minimum_available_physical_bytes": minimum["available_physical_bytes"],
        "startup_commit_allowance_bytes": allowance,
        "projected_post_start_commit_headroom_bytes": minimum["commit_headroom_bytes"] - allowance,
        "minimum_projected_commit_reserve_bytes": reserve,
        "stop_commit_headroom_floor_bytes": 2**30,
        "proposed_workers": args.jobs,
        "releasable_private_commit_bytes": 0,
        "required_headroom": required,
        "held_pool_recovery_rule": "Resume four to six BelowNormal workers only with at least 4 GiB sustained/fresh direct commit headroom and at least 2 GiB projected reserve after 500 MiB per worker plus 64 MiB coordinator startup. No old pool remains; no releasable old memory is counted. Physical availability is monitored; stop only the verified reference pool if true commit headroom falls below 1 GiB or execution errors occur.",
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
    if {r["run_id"] for r in checkpoints} != set(held):
        raise ValueError("A held checkpoint is missing")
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
        "operational_memory_model": "direct_commit_budget_v2",
        "validated_startup_environment": startup,
    }
    write_json(args.output, receipt)
    fresh = windows_memory()
    receipt["memory_gate_immediately_before_resume"] = {
        **gate,
        "fresh_before_resume": fresh,
        "minimum_commit_headroom_bytes": min(minimum["commit_headroom_bytes"], fresh["commit_headroom_bytes"]),
        "projected_post_start_commit_headroom_bytes": min(minimum["commit_headroom_bytes"], fresh["commit_headroom_bytes"]) - allowance,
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
                priorities = []
                previous_priority = int(process.nice())
                process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                priorities.append({"pid": process.pid, "before": previous_priority, "after": int(process.nice()), "is_coordinator": True})
                deadline = time.monotonic() + 20
                while len(process.children()) != args.jobs and time.monotonic() < deadline:
                    time.sleep(0.2)
                _, workers, _ = t.verified_tree(record)
                for worker in workers:
                    previous_priority = int(worker.nice())
                    worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                    priorities.append({"pid": worker.pid, "before": previous_priority, "after": int(worker.nice()), "is_coordinator": False})
                receipt["operational_priorities"] = priorities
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

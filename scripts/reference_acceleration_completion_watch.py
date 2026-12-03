"""Monitor the frozen reference pool and run its authorized final gates in order.

This supervisor never changes experiments, kills processes, or publishes results.
It stops with an explicit failure receipt if execution or a final gate fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "artifacts/reference_acceleration_watch_state.json"
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def stamp():
    return datetime.now(UTC).isoformat()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def write_state(value):
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, STATE)


def progress(plan):
    completed = 0
    rounds = 0
    failures = []
    for expected in plan["expected"]:
        directory = ROOT / "runs/reference_v4" / expected["run_id"]
        summary = directory / "summary.json"
        if not summary.exists():
            continue
        value = json.loads(summary.read_text())
        if value.get("status") == "failed":
            failures.append(expected["run_id"])
        if value.get("status") == "completed":
            if (
                value["completed_rounds"] != plan["horizon"]
                or value["code_hash"] != plan["code_hash"]
                or value["config_hash"] != expected["config_hash"]
            ):
                raise ValueError("Completed summary differs from frozen plan")
            completed += 1
            rounds += value["completed_rounds"]
        elif (directory / "metrics.csv").exists():
            contents = (directory / "metrics.csv").read_text()
            rows = list(csv.DictReader(contents.splitlines()))
            if rows:
                rounds += int(rows[-1]["round"])
    return {"completed_runs": completed, "recorded_rounds": rounds, "failed_runs": failures}


def verify_frozen_inputs(plan, amendment):
    for relative, expected in amendment["bound_files"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Bound execution input changed: {relative}")
    source = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")) + [ROOT / "pyproject.toml", ROOT / "uv.lock"]:
        source.update(path.relative_to(ROOT).as_posix().encode())
        source.update(path.read_bytes())
    if source.hexdigest() != plan["code_hash"]:
        raise ValueError("Frozen scientific source changed")
    if digest(ROOT / "configs/reference_v4.yaml") != plan["config_sha256"]:
        raise ValueError("Frozen scientific configuration changed")


def final_phase(state, script):
    label = Path(script).stem
    stdout = ROOT / "artifacts" / f"reference_acceleration_final_{label}.stdout.log"
    stderr = ROOT / "artifacts" / f"reference_acceleration_final_{label}.stderr.log"
    environment = os.environ.copy()
    environment.update(THREAD_ENV)
    phase = {
        "script": script,
        "script_sha256": digest(ROOT / script),
        "started_at_utc": stamp(),
        "stdout": str(stdout.relative_to(ROOT)),
        "stderr": str(stderr.relative_to(ROOT)),
        "status": "running",
    }
    state["final_phases"].append(phase)
    state.update(status="final_gate_running", updated_at_utc=stamp())
    write_state(state)
    print(json.dumps({"event": "final_phase_started", **phase}), flush=True)
    with stdout.open("xb") as out, stderr.open("xb") as err:
        result = subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=ROOT,
            env=environment,
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    phase.update(
        status="passed" if result.returncode == 0 else "failed",
        returncode=result.returncode,
        finished_at_utc=stamp(),
    )
    write_state(state)
    if result.returncode:
        raise RuntimeError(f"Final phase failed: {script}; inspect {stderr}")
    print(json.dumps({"event": "final_phase_passed", "script": script}), flush=True)


def main():
    if STATE.exists():
        raise FileExistsError("Preserve an existing supervisor receipt before starting another")
    process_record = json.loads(
        (ROOT / "artifacts/reference_acceleration_process.json").read_text()
    )
    coordinator = psutil.Process(process_record["pid"])
    command = coordinator.cmdline()
    if str(ROOT / "scripts/reference_acceleration_run.py") not in command:
        raise ValueError("Unexpected reference coordinator")
    plan = json.loads((ROOT / "artifacts/reference_v4_plan.json").read_text())
    amendment = json.loads((ROOT / "artifacts/reference_v4_execution_amendment.json").read_text())
    state = {
        "kind": "operational_reference_completion_supervision",
        "started_at_utc": stamp(),
        "supervisor_pid": os.getpid(),
        "supervisor_script_sha256": digest(Path(__file__)),
        "coordinator_pid": coordinator.pid,
        "coordinator_created": coordinator.create_time(),
        "coordinator_command": command,
        "source_hash": plan["code_hash"],
        "final_phases": [],
    }
    last_completed = -1
    last_report_rounds = 0
    try:
        while True:
            verify_frozen_inputs(plan, amendment)
            current = progress(plan)
            live = coordinator.is_running()
            workers = []
            if live:
                for worker in coordinator.children(recursive=True):
                    try:
                        memory = worker.memory_info()
                        workers.append(
                            {
                                "pid": worker.pid,
                                "rss_bytes": memory.rss,
                                "private_commit_bytes": memory.private,
                            }
                        )
                    except psutil.NoSuchProcess:
                        pass
            state.update(
                status="monitoring",
                updated_at_utc=stamp(),
                progress=current,
                coordinator_alive=live,
                workers=workers,
                available_physical_bytes=psutil.virtual_memory().available,
            )
            write_state(state)
            if (
                current["completed_runs"] != last_completed
                or current["recorded_rounds"] >= last_report_rounds + 5_000_000
            ):
                print(
                    json.dumps(
                        {
                            "event": "reference_progress",
                            "at_utc": stamp(),
                            **current,
                            "available_gib": state["available_physical_bytes"] / 2**30,
                        }
                    ),
                    flush=True,
                )
                last_completed = current["completed_runs"]
                last_report_rounds = current["recorded_rounds"]
            if current["failed_runs"]:
                raise RuntimeError(f"Reference runs failed: {current['failed_runs']}")
            complete_path = ROOT / "artifacts/reference_acceleration_completion.json"
            if complete_path.exists():
                complete = json.loads(complete_path.read_text())
                if (
                    complete["status"] != "completed_and_analyzed"
                    or complete["runs"] != plan["runs"]
                    or complete["rounds"] != plan["total_rounds"]
                    or complete["amendment_sha256"]
                    != digest(ROOT / "artifacts/reference_v4_execution_amendment.json")
                    or current["completed_runs"] != plan["runs"]
                ):
                    raise ValueError(
                        "Completion receipt does not establish the complete frozen cohort"
                    )
                break
            if not live:
                raise RuntimeError(
                    "Reference coordinator exited before automatic analysis completed"
                )
            time.sleep(30)
        for script in (
            "scripts/check_reference_v4.py",
            "scripts/reference_v4_publication.py",
            "scripts/reference_v4_class_balance.py",
        ):
            final_phase(state, script)
        state.update(status="complete_all_final_gates_passed", completed_at_utc=stamp())
        write_state(state)
        print(
            json.dumps({"event": "reference_all_final_gates_passed", "at_utc": stamp()}), flush=True
        )
    except Exception as error:
        state.update(status="failed_requires_review", failed_at_utc=stamp(), error=repr(error))
        write_state(state)
        print(
            json.dumps({"event": "reference_supervision_failed", "error": repr(error)}), flush=True
        )
        raise


if __name__ == "__main__":
    main()

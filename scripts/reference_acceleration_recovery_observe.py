"""Low-overhead Windows physical/commit observations for a held or resumed pool.

The locked psutil Windows backend returns (total physical, available physical,
commit limit, free system commit). Its public swap.free is not commit headroom.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
from psutil._pswindows import cext


def windows_memory():
    total_physical, available, commit_limit, commit_free = cext.virtual_mem()
    return {
        "available_physical_bytes": available,
        "total_physical_bytes": total_physical,
        "committed_bytes": commit_limit - commit_free,
        "commit_limit_bytes": commit_limit,
        "commit_headroom_bytes": commit_free,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--watch-process", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior observation or guard receipts")
    root = Path(__file__).resolve().parents[1]
    if args.watch_process:
        process = psutil.Process(args.watch_process)
        if str(root / "scripts/reference_acceleration_run.py") not in process.cmdline():
            raise ValueError("Only observe the exact local reference coordinator")
        coordinator = process.pid
        creation = process.create_time()
    else:
        hold = json.loads(
            (root / "artifacts/reference_acceleration_20261203T0912_resource_hold.json").read_text()
        )
        coordinator = hold["old_process_record"]["pid"]
        process, creation = None, None
    observations = []
    last_status = None
    psutil.cpu_percent(interval=None)
    while True:
        if observations:
            time.sleep(args.interval)
        row = {
            "at_utc": datetime.now(UTC).isoformat(),
            **windows_memory(),
            "system_cpu_percent": psutil.cpu_percent(interval=None),
        }
        observations.append(row)
        observations = observations[-args.samples :]
        alive = process.is_running() if process else False
        alert = row["commit_headroom_bytes"] < 2**30 or row["available_physical_bytes"] < 64 * 2**20
        status = (
            ("resource_pressure_alert" if alert else "monitoring")
            if alive
            else "coordinator_exited"
        )
        receipt = {
            "kind": "direct_windows_resource_observation_after_reference_hold"
            if process is None
            else "direct_windows_reference_resource_guard",
            "status": status if process else "observation",
            "coordinator": coordinator,
            "coordinator_created": creation,
            "coordinator_stopped": not alive,
            "observer_pid": os.getpid(),
            "measurement_api": "locked psutil Windows cext.virtual_mem (free system commit, not swap.free)",
            "observations": observations,
            "minimum_available_gib": min(r["available_physical_bytes"] for r in observations)
            / 2**30,
            "minimum_commit_headroom_gib": min(r["commit_headroom_bytes"] for r in observations)
            / 2**30,
            "mean_cpu_percent": sum(r["system_cpu_percent"] for r in observations)
            / len(observations),
        }
        if process or len(observations) >= args.samples:
            temporary = args.output.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(receipt, indent=2) + "\n")
            os.replace(temporary, args.output)
        if process and status != last_status:
            print(json.dumps({"status": status, **row}), flush=True)
            last_status = status
        if (process and not alive) or (not process and len(observations) >= args.samples):
            print(
                json.dumps(
                    {
                        k: receipt[k]
                        for k in (
                            "status",
                            "coordinator",
                            "minimum_available_gib",
                            "minimum_commit_headroom_gib",
                            "mean_cpu_percent",
                        )
                    }
                ),
                flush=True,
            )
            return


if __name__ == "__main__":
    main()

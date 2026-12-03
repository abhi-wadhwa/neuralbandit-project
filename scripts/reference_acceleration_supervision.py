"""Read-only resource observations for the active reference execution pool."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists():
        raise FileExistsError("Preserve previous supervision receipts")
    process_record = json.loads(
        (root / "artifacts/reference_acceleration_process.json").read_text()
    )
    coordinator = psutil.Process(process_record["pid"])
    command = coordinator.cmdline()
    if "reference_acceleration_run.py" not in " ".join(command):
        raise ValueError("Process record does not identify the expected coordinator")
    rows = []
    psutil.cpu_percent(interval=None)
    for i in range(args.samples):
        if i:
            time.sleep(args.interval)
        workers = []
        for child in coordinator.children(recursive=True):
            try:
                memory = child.memory_info()
                workers.append(
                    {
                        "pid": child.pid,
                        "parent_pid": child.ppid(),
                        "created": child.create_time(),
                        "rss_bytes": memory.rss,
                        "peak_working_set_bytes": getattr(memory, "peak_wset", memory.rss),
                        "private_commit_bytes": getattr(memory, "private", memory.vms),
                        "cpu_seconds": sum(child.cpu_times()[:2]),
                    }
                )
            except psutil.NoSuchProcess:
                pass
        rows.append(
            {
                "at_utc": datetime.now(UTC).isoformat(),
                "available_physical_bytes": psutil.virtual_memory().available,
                "system_cpu_percent": psutil.cpu_percent(interval=None),
                "workers": workers,
            }
        )
    result = {
        "coordinator": coordinator.pid,
        "coordinator_created": coordinator.create_time(),
        "coordinator_command": command,
        "observations": rows,
        "minimum_available_gib": min(r["available_physical_bytes"] for r in rows) / 2**30,
        "maximum_available_gib": max(r["available_physical_bytes"] for r in rows) / 2**30,
        "mean_cpu_percent_excluding_initial": sum(r["system_cpu_percent"] for r in rows[1:])
        / max(1, len(rows) - 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}))


if __name__ == "__main__":
    main()

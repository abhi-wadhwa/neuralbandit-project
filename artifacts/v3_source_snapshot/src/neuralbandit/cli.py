"""Command-line entry points for local reproducible research."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from .checkpoint import write_json
from .config import canonical_hash, resolve_configs


def _summaries(path: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.rglob("summary.json"))]


def freeze_selection(input_dir: Path, output: Path) -> dict:
    manifest_path = input_dir / "sweep_manifest.json"
    if not manifest_path.exists():
        raise ValueError("tuning sweep manifest is required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("cannot freeze an incomplete or failed tuning sweep")
    summaries = _summaries(input_dir)
    if {s["run_id"] for s in summaries} != {x["run_id"] for x in manifest["expected"]}:
        raise ValueError("tuning artifacts do not match planned runs")
    groups = defaultdict(lambda: defaultdict(list))
    expected = {item["run_id"]: item for item in manifest["expected"]}
    if len(summaries) != len(expected):
        raise ValueError("duplicate tuning run artifacts")
    matched_worlds = {}
    for summary in summaries:
        if summary.get("status") != "completed" or summary["track"] != "tuning":
            raise ValueError("freeze accepts completed tuning runs only")
        if summary["code_hash"] != manifest["code_hash"]:
            raise ValueError("mixed code versions in tuning")
        if any(
            summary.get(key) != expected[summary["run_id"]].get(key)
            for key in ("seed", "algorithm", "environment", "config_hash")
        ):
            raise ValueError("tuning result disagrees with expected manifest")
        if (
            not math.isfinite(summary["cumulative_reward"])
            or not 0 <= summary["cumulative_reward"] <= summary["horizon"]
        ):
            raise ValueError("invalid tuning reward")
        world_key = (summary["environment"], summary["seed"], summary["horizon"])
        world_hash = (summary["data_hash"], summary["environment_config_hash"])
        if world_key in matched_worlds and matched_worlds[world_key] != world_hash:
            raise ValueError("tuning methods did not see matched environments")
        matched_worlds[world_key] = world_hash
        group = summary.get("tuning_group")
        if group:
            groups[group][summary["algorithm"]].append(summary)
    if not groups:
        raise ValueError("no tuning_group specified")
    selections = {}
    for group, candidates in sorted(groups.items()):
        if len(candidates) > 12:
            raise ValueError("more than 12 candidates in a tuning group")
        for candidate_runs in candidates.values():
            agent_hashes = {
                canonical_hash({k: v for k, v in s["config"]["agent"].items() if k != "label"})
                for s in candidate_runs
            }
            if len(agent_hashes) != 1:
                raise ValueError("candidate label mixes different agent configurations")
        coverage = [
            {(s["environment"], s["seed"], s["horizon"]) for s in runs}
            for runs in candidates.values()
        ]
        if any(
            len(runs) != len(covered)
            for runs, covered in zip(candidates.values(), coverage, strict=True)
        ):
            raise ValueError("duplicate seed/environment/horizon within tuning candidate")
        if any(c != coverage[0] for c in coverage):
            raise ValueError("tuning candidates lack matched seed/environment/horizon coverage")
        scores = {
            label: statistics.mean(s["cumulative_reward"] / s["horizon"] for s in runs)
            for label, runs in candidates.items()
        }
        winner = min(scores, key=lambda label: (-scores[label], label))
        example = candidates[winner][0]
        selections[group] = {
            "candidate": winner,
            "agent": example["config"]["agent"],
            "mean_reward": scores[winner],
            "candidate_scores": scores,
            "run_ids": [s["run_id"] for s in candidates[winner]],
        }
    value = {
        "schema_version": 1,
        "status": "frozen",
        "selections": selections,
        "tuning_seeds": sorted({s["seed"] for s in summaries}),
        "code_hash": manifest["code_hash"],
        "tuning_manifest_hash": canonical_hash(manifest),
        "selection_rule": "maximum mean reward across declared tuning environments and seeds; lexicographic tie-break",
        "created_at": datetime.now(UTC).isoformat(),
    }
    if output.exists():
        raise FileExistsError(
            "selection file already exists; choose a new version, do not overwrite"
        )
    write_json(output, value)
    return value


def preflight(configs: list[dict], profile: Path | None, jobs: int) -> dict:
    completed = (
        [s for s in _summaries(profile) if s.get("status") == "completed"] if profile else []
    )
    rates = defaultdict(list)
    for summary in completed:
        rates[summary["config"]["agent"]["name"]].append(summary["rounds_per_second"])
    fallback = min((x for values in rates.values() for x in values), default=0)
    seconds, unprofiled = 0.0, set()
    for config in configs:
        agent = config["agent"]["name"]
        rate = statistics.median(rates[agent]) if agent in rates else fallback
        if agent not in rates:
            unprofiled.add(agent)
        if rate:
            seconds += config["horizon"] / rate
    import psutil

    ram = psutil.virtual_memory().available
    per_worker = max((s.get("peak_rss_bytes", 0) for s in completed), default=512 * 1024**2)
    cap = max(1, min(os.cpu_count() or 1, int(ram * 0.6 / per_worker)))
    value = {
        "runs": len(configs),
        "total_rounds": sum(c["horizon"] for c in configs),
        "requested_workers": jobs,
        "recommended_worker_cap": cap,
        "estimated_serial_hours": seconds / 3600 if completed else None,
        "ideal_parallel_hours": seconds / max(1, jobs) / 3600 if completed else None,
        "estimated_checkpoint_disk_gib": sum(c["horizon"] * 16 + 5 * 1024**2 for c in configs)
        / 1024**3,
        "unprofiled_agents": sorted(unprofiled),
        "notes": [
            "Runtime is an estimate; context dimensions, method, I/O and contention change throughput.",
            "Unprofiled agents use the slowest available measured rate; this is not a benchmark.",
            "Checkpoint/disk estimate excludes datasets and optional full traces.",
        ],
    }
    if jobs > cap:
        value["notes"].append("Requested workers exceed measured memory/CPU recommendation.")
    return value


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neuralbandit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "sweep", "tune"):
        item = sub.add_parser(command)
        item.add_argument("--config", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--selection", type=Path)
        item.add_argument("--jobs", type=int, default=1)
        item.add_argument("--resume", action="store_true")
        item.add_argument("--stop-after", type=int)
    item = sub.add_parser("preflight")
    item.add_argument("--config", type=Path, required=True)
    item.add_argument("--profile", type=Path)
    item.add_argument("--selection", type=Path)
    item.add_argument("--jobs", type=int, default=1)
    item = sub.add_parser("freeze")
    item.add_argument("--input", type=Path, required=True)
    item.add_argument("--output", type=Path, required=True)
    item = sub.add_parser("data")
    data = item.add_subparsers(dest="data_command", required=True)
    prepare = data.add_parser("prepare")
    prepare.add_argument("--dataset", choices=["covtype"], required=True)
    prepare.add_argument("--output", type=Path, required=True)
    item = sub.add_parser("report")
    item.add_argument("--evaluation", type=Path, action="append", default=[])
    item.add_argument("--ablations", type=Path, action="append", default=[])
    item.add_argument("--reference", type=Path, action="append", default=[])
    item.add_argument("--output", type=Path, required=True)
    item.add_argument("--allow-incomplete", action="store_true")
    item = sub.add_parser("verify")
    item.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        if args.command in {"run", "sweep", "tune", "preflight"}:
            configs = resolve_configs(args.config, args.selection)
            if getattr(args, "jobs", 1) <= 0:
                raise ValueError("--jobs must be positive")
            if getattr(args, "stop_after", None) is not None and args.stop_after <= 0:
                raise ValueError("--stop-after must be positive")
            if args.selection:
                selected = json.loads(args.selection.read_text(encoding="utf-8"))
                if any(
                    c["track"] not in {"tuning", "pilot", "smoke"}
                    and set(c["seeds"]) & set(selected["tuning_seeds"])
                    for c in configs
                ):
                    raise ValueError("evaluation seeds overlap frozen tuning seeds")
                from .runner import code_identity

                if selected["code_hash"] != code_identity()["code_hash"]:
                    raise ValueError(
                        "code differs from the frozen tuning version; retune after changes"
                    )
            if args.command == "preflight":
                value = preflight(configs, args.profile, args.jobs)
            else:
                if any(c.get("selection_key") and not c.get("selection_applied") for c in configs):
                    raise ValueError(
                        "this experiment requires frozen tuning choices: supply --selection"
                    )
                if args.command == "tune" and any(c["track"] != "tuning" for c in configs):
                    raise ValueError("tune command requires track=tuning")
                from .runner import execute_sweep

                values = execute_sweep(
                    configs, args.output, args.jobs, args.resume, args.stop_after
                )
                value = {
                    "runs": len(values),
                    "output": str(args.output.resolve()),
                    "statuses": sorted({x["status"] for x in values}),
                }
        elif args.command == "freeze":
            value = freeze_selection(args.input, args.output)
        elif args.command == "data":
            from .data import prepare_covtype

            value = prepare_covtype(args.output)
        elif args.command == "report":
            from .analysis import generate_report

            inputs = args.evaluation + args.ablations + args.reference
            if not inputs:
                raise ValueError("report needs at least one input directory")
            value = generate_report(inputs, args.output, allow_incomplete=args.allow_incomplete)
        else:
            from .analysis import verify_report

            value = verify_report(args.report)
            if not value.get("valid", False):
                print(json.dumps(value, indent=2))
                return 1
        print(json.dumps(value, indent=2, default=str, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())

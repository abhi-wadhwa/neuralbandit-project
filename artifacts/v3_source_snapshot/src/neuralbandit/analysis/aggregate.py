"""Validation and discovery of run records, without modifying the inputs."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


class ReportValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Run validation failed:\n" + "\n".join(errors))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def environment_label(summary: dict) -> str:
    value = summary["environment"]
    if isinstance(value, dict):
        return ":".join(str(value.get(k)) for k in ("name", "family") if value.get(k)) or canonical(
            value
        )
    return str(value)


def experiment_label(summary: dict) -> str:
    return str(summary.get("config", {}).get("experiment", "unspecified"))


def group_key(summary: dict) -> tuple[str, str, str]:
    return experiment_label(summary), str(summary["track"]), environment_label(summary)


@dataclass
class RunRecord:
    path: Path
    summary: dict
    metrics: list[dict]


REQUIRED_SUMMARY = {
    "status",
    "run_id",
    "seed",
    "algorithm",
    "environment",
    "track",
    "horizon",
    "cumulative_reward",
    "cumulative_regret",
    "regret_kind",
    "elapsed_seconds",
    "rounds_per_second",
    "config_hash",
    "code_hash",
    "data_hash",
    "config",
}
REQUIRED_METRICS = {
    "round",
    "cumulative_reward",
    "cumulative_regret",
    "mean_reward",
    "window_reward",
    "selector_entropy",
    "elapsed_seconds",
    "regime_id",
}


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_json(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _validate_metrics(path: Path, summary: dict) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_METRICS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"metrics columns missing: {sorted(missing)}")
        rows = []
        for raw in reader:
            row = {}
            for name in REQUIRED_METRICS:
                # Selector entropy is not applicable to several baselines.
                if name == "selector_entropy" and raw[name] in ("", "null", "None"):
                    row[name] = None
                    continue
                value = float(raw[name])
                if not math.isfinite(value):
                    raise ValueError(f"nonfinite metric {name}")
                if name in ("round", "regime_id"):
                    if not value.is_integer():
                        raise ValueError(f"noninteger metric {name}")
                    value = int(value)
                row[name] = value
            rows.append(row)
    if not rows:
        raise ValueError("metrics.csv contains no data rows")
    rounds = [r["round"] for r in rows]
    if any(t <= 0 or t > summary["horizon"] for t in rounds) or any(
        b <= a for a, b in itertools.pairwise(rounds)
    ):
        raise ValueError("metric rounds must strictly increase in 1..horizon")
    if rounds[-1] != summary["horizon"]:
        raise ValueError("final metrics round must equal horizon")
    for key in ("cumulative_reward", "cumulative_regret"):
        if not math.isclose(rows[-1][key], summary[key], rel_tol=1e-8, abs_tol=1e-6):
            raise ValueError(f"final {key} disagrees with summary")
    for row in rows:
        if not 0 <= row["cumulative_reward"] <= row["round"]:
            raise ValueError("cumulative reward outside bounded-reward range")
        if not math.isclose(
            row["mean_reward"], row["cumulative_reward"] / row["round"], rel_tol=1e-7, abs_tol=1e-7
        ):
            raise ValueError("mean_reward disagrees with cumulative counter")
        if not 0 <= row["window_reward"] <= 1:
            raise ValueError("window reward outside [0,1]")
        if row["elapsed_seconds"] < 0:
            raise ValueError("negative elapsed time")
    for a, b in itertools.pairwise(rows):
        gain = b["cumulative_reward"] - a["cumulative_reward"]
        if gain < 0 or gain > b["round"] - a["round"]:
            raise ValueError("cumulative reward increments are invalid")
    return rows


def discover_runs(
    input_dirs: list[Path], allow_incomplete: bool = False
) -> tuple[list[RunRecord], list[str], list[dict]]:
    """Load input directories and reject corrupt or scientifically mixed data.

    ``allow_incomplete`` permits missing/failed runs, never invalid numerical data,
    ambiguous duplicate replicates, or incompatible paired experiments.
    """
    if not input_dirs:
        raise ReportValidationError(["At least one input directory is required"])
    roots = list(dict.fromkeys(Path(p).resolve() for p in input_dirs))
    hard_errors, incomplete, provenance = [], [], []
    summary_paths, manifest_paths = set(), set()
    for root in roots:
        if not root.is_dir():
            hard_errors.append(f"Missing input directory: {root}")
            continue
        found = set(root.rglob("summary.json"))
        summary_paths.update(found)
        manifests = set(root.rglob("sweep_manifest.json"))
        manifest_paths.update(manifests)
        if not found:
            incomplete.append(f"No run summaries in {root}")
        if not manifests:
            incomplete.append(
                f"No sweep manifest in {root}; planned completeness cannot be verified"
            )

    records, by_id = [], {}
    for path in sorted(summary_paths):
        try:
            summary = _load_json(path)
            if not isinstance(summary, dict):
                raise TypeError("summary must be an object")
            if summary.get("status") != "completed":
                incomplete.append(
                    f"Noncompleted run {path.parent}: {summary.get('status', 'missing status')}"
                )
                continue
            missing = REQUIRED_SUMMARY - set(summary)
            if missing:
                raise ValueError(f"summary fields missing: {sorted(missing)}")
            if not isinstance(summary["seed"], int) or isinstance(summary["seed"], bool):
                raise TypeError("seed must be an integer")
            horizon = summary["horizon"]
            if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
                raise ValueError("horizon must be a positive integer")
            if not isinstance(summary["config"], dict):
                raise TypeError("config must be an object")
            for name in (
                "run_id",
                "algorithm",
                "track",
                "regret_kind",
                "config_hash",
                "code_hash",
                "data_hash",
            ):
                if not isinstance(summary[name], str) or not summary[name]:
                    raise ValueError(f"{name} must be a nonempty string")
            for name in (
                "cumulative_reward",
                "cumulative_regret",
                "elapsed_seconds",
                "rounds_per_second",
            ):
                if not _finite_number(summary[name]):
                    raise ValueError(f"{name} must be finite")
            if not 0 <= summary["cumulative_reward"] <= horizon:
                raise ValueError("cumulative reward outside [0,horizon]")
            if summary["elapsed_seconds"] <= 0 or summary["rounds_per_second"] <= 0:
                raise ValueError("runtime and throughput must be positive")
            rows = _validate_metrics(path.parent / "metrics.csv", summary)
            run_id = summary["run_id"]
            if run_id in by_id:
                raise ValueError(f"Duplicate run_id {run_id}")
            rec = RunRecord(path.parent, summary, rows)
            by_id[run_id] = rec
            records.append(rec)
            provenance.append({"path": str(path), "sha256": sha256(path), "kind": "run_summary"})
            metrics_path = path.parent / "metrics.csv"
            provenance.append(
                {"path": str(metrics_path), "sha256": sha256(metrics_path), "kind": "run_metrics"}
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            hard_errors.append(f"{path}: {exc}")

    expected_ids = set()
    for path in sorted(manifest_paths):
        try:
            manifest = _load_json(path)
            expected = manifest.get("expected")
            if not isinstance(expected, list) or not expected:
                raise ValueError("sweep manifest needs nonempty expected list")
            local_ids = set()
            for item in expected:
                run_id = item["run_id"]
                if run_id in local_ids:
                    raise ValueError(f"duplicate expected run_id {run_id}")
                local_ids.add(run_id)
                expected_ids.add(run_id)
                if run_id not in by_id:
                    incomplete.append(f"Required run missing or failed: {run_id} ({path})")
                    continue
                actual = by_id[run_id].summary
                for key in ("seed", "algorithm", "environment", "config_hash"):
                    if key in item and canonical(item[key]) != canonical(actual[key]):
                        raise ValueError(f"manifest {key} mismatch for {run_id}")
            provenance.append({"path": str(path), "sha256": sha256(path), "kind": "sweep_manifest"})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            hard_errors.append(f"{path}: {exc}")
    if manifest_paths:
        for run_id in set(by_id) - expected_ids:
            hard_errors.append(f"Completed run not declared in any sweep manifest: {run_id}")

    groups = defaultdict(list)
    for rec in records:
        groups[group_key(rec.summary)].append(rec)
    for key, group in groups.items():
        for field in ("horizon", "regret_kind", "code_hash"):
            if len({r.summary[field] for r in group}) > 1:
                hard_errors.append(f"Mixed {field} in comparable group {key}")
        env_hashes = {
            r.summary["environment_config_hash"]
            for r in group
            if "environment_config_hash" in r.summary
        }
        if len(env_hashes) > 1:
            hard_errors.append(f"Mixed environment_config_hash in comparable group {key}")
        seen = set()
        seed_data = defaultdict(set)
        algorithm_seeds = defaultdict(set)
        for rec in group:
            s = rec.summary
            pair = (s["algorithm"], s["seed"])
            if pair in seen:
                hard_errors.append(f"Duplicate algorithm/seed replicate in group {key}: {pair}")
            seen.add(pair)
            seed_data[s["seed"]].add(s["data_hash"])
            algorithm_seeds[s["algorithm"]].add(s["seed"])
        for seed, hashes in seed_data.items():
            if len(hashes) > 1:
                hard_errors.append(f"Paired data_hash mismatch in group {key}, seed {seed}")
        if len({tuple(sorted(seeds)) for seeds in algorithm_seeds.values()}) > 1:
            incomplete.append(f"Unmatched algorithm seed sets in group {key}")
    if not records:
        hard_errors.append("No valid completed runs to analyze")
    if hard_errors or (incomplete and not allow_incomplete):
        raise ReportValidationError(hard_errors + ([] if allow_incomplete else incomplete))
    return records, sorted(set(incomplete)), provenance

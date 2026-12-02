"""Sequential online runner with explicit evaluator/learner separation."""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil
import yaml
from threadpoolctl import threadpool_limits

from .analysis.diagnostics import committee_diagnostics
from .checkpoint import atomic_bytes, load_checkpoint, save_checkpoint, write_json
from .config import canonical_hash
from .rng import derive_seed

ROOT = Path(__file__).resolve().parents[2]


def code_identity() -> dict:
    package = Path(__file__).resolve().parent
    checkout = (ROOT / "src" / "neuralbandit").resolve() == package
    base = ROOT if checkout else package.parent
    files = (
        sorted((ROOT / "src").rglob("*.py")) + [ROOT / "pyproject.toml", ROOT / "uv.lock"]
        if checkout
        else sorted(package.rglob("*.py"))
    )
    digest = hashlib.sha256()
    for path in files:
        if path.exists():
            digest.update(path.relative_to(base).as_posix().encode())
            digest.update(path.read_bytes())
    if not checkout:
        # Wheels have no source-checkout lockfile. Include installed distribution
        # versions alongside package bytes instead of silently hashing nothing.
        installed = sorted(
            (dist.metadata.get("Name", ""), dist.version)
            for dist in importlib.metadata.distributions()
        )
        digest.update(json.dumps(installed, separators=(",", ":")).encode())

    def git(*args):
        if not checkout:
            return None
        try:
            result = subprocess.run(
                ["git", *args], cwd=ROOT, text=True, capture_output=True, timeout=5, check=False
            )
            return result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    return {
        "code_hash": digest.hexdigest(),
        "git_revision": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "python": platform.python_version(),
    }


def run_identity(config: dict, code_hash: str) -> str:
    return canonical_hash({"config": config, "code_hash": code_hash})[:20]


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def change_event_metrics(
    rewards: np.ndarray,
    regrets: np.ndarray,
    changes: list[int],
    completed: int,
    equal_difficulty: bool = False,
) -> list[dict]:
    """Windows use zero-based change boundaries; reported recovery is the confirming end round."""
    events = []
    for index, change in enumerate(changes):
        if change >= completed:
            continue
        end = min(changes[index + 1] if index + 1 < len(changes) else completed, completed)
        event = {
            "round": change,
            "post_change_regret": float(regrets[change : min(change + 5000, end)].sum()),
            "post_change_window_rounds": min(5000, end - change),
            "recovery_round": None,
            "recovery_censored": True,
            "recovery_applicable": equal_difficulty and change >= 5000,
        }
        if event["recovery_applicable"]:
            threshold = float(rewards[change - 5000 : change].mean()) - 0.02
            consecutive = 0
            for start in range(change, end - 999, 1000):
                consecutive = (
                    consecutive + 1 if rewards[start : start + 1000].mean() >= threshold else 0
                )
                if consecutive >= 3:
                    event["recovery_round"] = start + 1000
                    event["recovery_time"] = start + 1000 - change
                    event["recovery_censored"] = False
                    break
            event["recovery_threshold"] = threshold
        events.append(event)
    return events


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode())


def execute_run(
    config: dict,
    output: str | Path,
    resume: bool = False,
    stop_after: int | None = None,
    identity: dict | None = None,
) -> dict:
    """Execute one seed. stop_after deliberately leaves a resumable, non-complete run."""
    from .agents import build_agent
    from .environments import build_environment

    if len(config["seeds"]) != 1:
        raise ValueError("execute_run expects one resolved seed")
    if stop_after is not None and stop_after <= 0:
        raise ValueError("stop_after must be positive")
    config = copy.deepcopy(config)
    identity = identity or code_identity()
    seed = config["seeds"][0]
    run_id = run_identity(config, identity["code_hash"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    directory = output / run_id
    summary_path = directory / "summary.json"
    cached_summary = None
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("status") == "completed":
            if (
                resume
                and previous.get("config_hash") == canonical_hash(config)
                and previous.get("code_hash") == identity["code_hash"]
            ):
                cached_summary = previous
            else:
                raise FileExistsError(
                    f"completed run {directory}; use --resume to reuse, never overwrite"
                )
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise FileExistsError(f"run directory already exists: {directory}; use --resume")
    directory.mkdir(exist_ok=True)
    environment_seed = derive_seed(seed, "environment")
    agent_seed = derive_seed(seed, "agent")
    env_config = copy.deepcopy(config["environment"])
    if env_config["name"] == "covtype":
        data_dir = Path(env_config["data_dir"])
        if not data_dir.is_absolute():
            env_config["data_dir"] = str(ROOT / data_dir)
    env = build_environment(env_config, config["horizon"], environment_seed, track=config["track"])
    env_manifest = _jsonable(env.manifest())
    data_hash = canonical_hash(env_manifest)
    if cached_summary is not None:
        if cached_summary["data_hash"] != data_hash:
            raise ValueError("completed run data changed; refusing stale cached result")
        return cached_summary
    env_contract = {k: v for k, v in config["environment"].items() if k != "label"}
    agent = build_agent(config["agent"], env.context_dim, env.num_actions, agent_seed)
    horizon = config["horizon"]
    rewards = np.zeros(horizon, dtype=np.float64)
    regrets = np.zeros(horizon, dtype=np.float64)
    metrics, traces, diagnostic_rows, changes = [], [], [], []
    start_round = 0
    elapsed_before = 0.0
    cumulative_reward = cumulative_regret = 0.0
    last_entropy = None
    last_entropy_round = None
    expected_action_totals = np.zeros(env.num_actions, dtype=np.float64)
    dynamic_oracle_total = 0.0
    network_ips_sum = network_ips_squared_sum = 0.0
    network_ips_max = 0.0
    large_network_ips_count = 0
    update_norm_state = None
    if config["agent"]["committee"].get("track_update_norms") and hasattr(agent, "committee"):
        size = agent.committee.num_models
        update_norm_state = {
            "sum": np.zeros(size),
            "maximum": np.zeros(size),
            "above_one": np.zeros(size, dtype=np.int64),
            "count": 0,
        }
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    base = {
        "schema_version": 1,
        "run_id": run_id,
        "seed": seed,
        "algorithm": config["agent"]["label"],
        "environment": config["environment"]["label"],
        "track": config["track"],
        "horizon": horizon,
        "config": config,
        "config_hash": canonical_hash(config),
        "code_hash": identity["code_hash"],
        "data_hash": data_hash,
        "environment_config_hash": canonical_hash(env_contract),
        "tuning_group": config.get("tuning_group"),
        "implementation_metadata": getattr(agent, "implementation_metadata", {}),
        "regret_kind": "perfect_label_regret"
        if env_config["name"] == "covtype"
        else "pseudo_regret",
    }
    checkpoint_path = directory / "checkpoint.pt"
    if resume and checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path)
        if any(checkpoint[key] != base[key] for key in ("config_hash", "code_hash", "data_hash")):
            raise ValueError("checkpoint config/code/data hashes do not match")
        start_round = checkpoint["completed_rounds"]
        agent.load_state_dict(checkpoint["agent"])
        rewards[:start_round] = checkpoint["rewards"]
        regrets[:start_round] = checkpoint["regrets"]
        metrics, traces = checkpoint["metrics"], checkpoint["traces"]
        diagnostic_rows, changes = checkpoint["diagnostic_rows"], checkpoint["changes"]
        elapsed_before = checkpoint["elapsed_seconds"]
        cumulative_reward = checkpoint["cumulative_reward"]
        cumulative_regret = checkpoint["cumulative_regret"]
        peak_rss = max(peak_rss, checkpoint["peak_rss_bytes"])
        last_entropy = checkpoint.get("last_entropy")
        last_entropy_round = checkpoint.get("last_entropy_round")
        expected_action_totals = checkpoint["expected_action_totals"].copy()
        dynamic_oracle_total = checkpoint["dynamic_oracle_total"]
        network_ips_sum = checkpoint["network_ips_sum"]
        network_ips_squared_sum = checkpoint["network_ips_squared_sum"]
        network_ips_max = checkpoint["network_ips_max"]
        large_network_ips_count = checkpoint["large_network_ips_count"]
        update_norm_state = checkpoint.get("update_norm_state")
    manifest = {
        **base,
        **identity,
        "environment_manifest": env_manifest,
        "environment_seed": environment_seed,
        "agent_seed": agent_seed,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads_per_worker": config["threads_per_worker"],
        "started_at": datetime.now(UTC).isoformat(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "pydantic")
        },
    }
    if not (directory / "manifest.json").exists():
        write_json(directory / "manifest.json", manifest)
        atomic_bytes(
            directory / "config.resolved.yaml", yaml.safe_dump(config, sort_keys=True).encode()
        )
    started = time.perf_counter()
    limit = min(horizon, start_round + stop_after) if stop_after else horizon
    completed = start_round

    def save_state():
        elapsed = elapsed_before + time.perf_counter() - started
        save_checkpoint(
            checkpoint_path,
            {
                "schema_version": 1,
                **base,
                "completed_rounds": completed,
                "agent": agent.state_dict(),
                "rewards": rewards[:completed],
                "regrets": regrets[:completed],
                "metrics": metrics,
                "traces": traces,
                "diagnostic_rows": diagnostic_rows,
                "changes": changes,
                "elapsed_seconds": elapsed,
                "cumulative_reward": cumulative_reward,
                "cumulative_regret": cumulative_regret,
                "peak_rss_bytes": peak_rss,
                "last_entropy": last_entropy,
                "last_entropy_round": last_entropy_round,
                "expected_action_totals": expected_action_totals,
                "dynamic_oracle_total": dynamic_oracle_total,
                "network_ips_sum": network_ips_sum,
                "network_ips_squared_sum": network_ips_squared_sum,
                "network_ips_max": network_ips_max,
                "large_network_ips_count": large_network_ips_count,
                "update_norm_state": update_norm_state,
            },
        )
        _write_csv(directory / "metrics.csv", metrics)
        if traces:
            _write_csv(directory / "trace.csv", traces)

    write_json(summary_path, {**base, "status": "running", "completed_rounds": completed})
    try:
        with threadpool_limits(limits=config["threads_per_worker"]):
            for t in range(start_round, limit):
                item = env.round(t)
                decision = agent.act(item.context)
                reward = float(item.potential_rewards[decision.action])
                regret = float(
                    np.max(item.expected_rewards) - item.expected_rewards[decision.action]
                )
                if (
                    not np.isfinite(reward)
                    or not np.isfinite(regret)
                    or not 0 <= reward <= 1
                    or regret < -1e-12
                ):
                    raise ValueError("invalid evaluator reward or regret")
                if item.is_change:
                    changes.append(t)
                interval = config["logging"]["interval"]
                if config["logging"]["diagnostics"] and (t % interval == 0 or t == horizon - 1):
                    diagnostic = agent.diagnostics(item.context)
                    record = {"round": t}
                    if "model_probabilities" in diagnostic:
                        probabilities = np.asarray(diagnostic["model_probabilities"], dtype=float)
                        last_entropy = float(
                            -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)))
                        )
                        last_entropy_round = t
                        record["model_probabilities"] = probabilities.copy()
                    if "predictions" in diagnostic:
                        predictions = np.atleast_2d(diagnostic["predictions"])
                        record["greedy_expected_rewards"] = np.asarray(item.expected_rewards)[
                            predictions.argmax(axis=1)
                        ].copy()
                        if config["agent"]["name"] in {"neuralbandit1", "neuralbandit2"}:
                            record.update(
                                committee_diagnostics(
                                    predictions,
                                    diagnostic["model_probabilities"],
                                    item.expected_rewards,
                                    config["agent"]["action_exploration"],
                                )
                            )
                    diagnostic_rows.append(record)
                pending = getattr(agent, "pending", None) or {}
                network_update_propensity = pending.get(
                    "network_update_propensity", decision.action_propensity
                )
                marginal_action_propensity = pending.get("marginal_action_propensity")
                network_update_scale = pending.get("network_update_scale", 1.0)
                # The only feedback crossing the learner boundary is the selected action's scalar reward.
                agent.observe(decision.token, reward)
                if update_norm_state is not None:
                    norms = np.asarray(agent.committee.last_update_norms)
                    update_norm_state["sum"] += norms
                    update_norm_state["maximum"] = np.maximum(update_norm_state["maximum"], norms)
                    update_norm_state["above_one"] += norms > 1
                    update_norm_state["count"] += 1
                rewards[t], regrets[t] = reward, max(0.0, regret)
                cumulative_reward += reward
                cumulative_regret += max(0.0, regret)
                expected_action_totals += item.expected_rewards
                dynamic_oracle_total += float(np.max(item.expected_rewards))
                if config["agent"]["name"].startswith("neuralbandit"):
                    inverse = network_update_scale / network_update_propensity
                    network_ips_sum += inverse
                    network_ips_squared_sum += inverse * inverse
                    network_ips_max = max(network_ips_max, inverse)
                    large_network_ips_count += int(inverse > 100)
                completed = t + 1
                if config["logging"]["full_round_trace"]:
                    traces.append(
                        {
                            "round": completed,
                            "action": decision.action,
                            "model": decision.model,
                            "reward": reward,
                            "regret": regret,
                            "action_propensity": decision.action_propensity,
                            "model_propensity": decision.model_propensity,
                            "network_update_propensity": network_update_propensity,
                            "network_update_scale": network_update_scale,
                            "marginal_action_propensity": marginal_action_propensity,
                        }
                    )
                if completed % interval == 0 or completed == horizon:
                    elapsed = elapsed_before + time.perf_counter() - started
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    window_start = metrics[-1]["round"] if metrics else 0
                    metrics.append(
                        {
                            "round": completed,
                            "cumulative_reward": cumulative_reward,
                            "cumulative_regret": cumulative_regret,
                            "mean_reward": cumulative_reward / completed,
                            "window_reward": float(rewards[window_start:completed].mean()),
                            "selector_entropy": last_entropy,
                            "selector_entropy_round": last_entropy_round,
                            "elapsed_seconds": elapsed,
                            "regime_id": int(item.regime_id),
                        }
                    )
                if completed % config["logging"]["checkpoint_interval"] == 0:
                    save_state()
            save_state()
        elapsed = elapsed_before + time.perf_counter() - started
        if code_identity()["code_hash"] != identity["code_hash"]:
            raise RuntimeError("source changed during the run; result cannot be certified")
        summary = {
            **base,
            "status": "completed" if completed == horizon else "paused",
            "completed_rounds": completed,
            "cumulative_reward": cumulative_reward,
            "cumulative_regret": cumulative_regret,
            "mean_reward": cumulative_reward / max(1, completed),
            "elapsed_seconds": elapsed,
            "rounds_per_second": completed / max(elapsed, 1e-12),
            "peak_rss_bytes": peak_rss,
            "expected_cumulative_reward": dynamic_oracle_total - cumulative_regret,
            "dynamic_oracle_expected_reward": dynamic_oracle_total,
            "best_fixed_action_expected_reward": float(expected_action_totals.max()),
            "uniform_policy_expected_reward": float(expected_action_totals.mean()),
            "expected_action_totals": expected_action_totals.tolist(),
            "network_step_diagnostics": {
                "mean_l2_per_model": (update_norm_state["sum"] / max(1, completed)).tolist(),
                "max_l2_per_model": update_norm_state["maximum"].tolist(),
                "fraction_l2_above_one_per_model": (
                    update_norm_state["above_one"] / max(1, completed)
                ).tolist(),
                "interpretation": "actual selected-action parameter-step Euclidean norms, not function-space changes",
            }
            if update_norm_state is not None
            else None,
            "network_ips_diagnostics": {
                "sum": network_ips_sum,
                "sum_squares": network_ips_squared_sum,
                "maximum": network_ips_max,
                "fraction_above_100": large_network_ips_count / max(1, completed),
                "weight_ess_fraction": network_ips_sum**2
                / max(network_ips_squared_sum * completed, 1e-300),
                "interpretation": "descriptive update-weight concentration; not independent effective samples",
            }
            if config["agent"]["name"].startswith("neuralbandit")
            else None,
            "change_events": change_event_metrics(
                rewards,
                regrets,
                changes,
                completed,
                env_config["name"] == "covtype"
                or env_config.get("drift_mode") == "label_permutation",
            ),
            "finished_at": datetime.now(UTC).isoformat(),
        }
        write_json(summary_path, summary)
        if diagnostic_rows:
            arrays = {"rounds": np.array([x["round"] for x in diagnostic_rows])}
            for key in sorted(set.intersection(*(set(row) for row in diagnostic_rows)) - {"round"}):
                if all(key in x for x in diagnostic_rows):
                    arrays[key] = np.stack([x[key] for x in diagnostic_rows])
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            atomic_bytes(directory / "diagnostics.npz", buffer.getvalue())
        with (directory / "stdout.log").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        k: summary[k]
                        for k in (
                            "status",
                            "completed_rounds",
                            "cumulative_reward",
                            "elapsed_seconds",
                        )
                    }
                )
                + "\n"
            )
        return summary
    except BaseException as error:
        # Preserve the last complete-round checkpoint; a partly failed update is not resumable state.
        failure = {
            **base,
            "status": "failed",
            "completed_rounds": completed,
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
        write_json(summary_path, failure)
        (directory / "stdout.log").write_text(failure["traceback"], encoding="utf-8")
        raise


def execute_sweep(
    configs: list[dict],
    output: str | Path,
    jobs: int = 1,
    resume: bool = False,
    stop_after: int | None = None,
) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if jobs <= 0:
        raise ValueError("jobs must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = code_identity()
    expected = [
        {
            "run_id": run_identity(c, identity["code_hash"]),
            "seed": c["seeds"][0],
            "algorithm": c["agent"]["label"],
            "environment": c["environment"]["label"],
            "config_hash": canonical_hash(c),
        }
        for c in configs
    ]
    manifest = {
        "schema_version": 1,
        "code_hash": identity["code_hash"],
        "expected": expected,
        "total_rounds": sum(c["horizon"] for c in configs),
        "status": "running",
    }
    manifest_path = output / "sweep_manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior["expected"] != expected:
            raise ValueError("output already belongs to another sweep/config/code version")
        if not resume:
            raise FileExistsError("sweep exists; specify --resume or a fresh output")
    write_json(manifest_path, manifest)
    results, errors = [], []
    if jobs == 1:
        for config in configs:
            try:
                result = execute_run(config, output, resume, stop_after, identity)
                results.append(result)
                print(
                    f"{result['algorithm']} seed={result['seed']}: {result['status']}, reward={result.get('cumulative_reward', 0):.0f}",
                    flush=True,
                )
            except Exception as error:
                errors.append(repr(error))
                break
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            pending = {
                executor.submit(execute_run, c, output, resume, stop_after, identity): c
                for c in configs
            }
            for future in as_completed(pending):
                try:
                    result = future.result()
                    results.append(result)
                    print(
                        f"{result['algorithm']} seed={result['seed']}: {result['status']}, reward={result.get('cumulative_reward', 0):.0f}",
                        flush=True,
                    )
                except Exception as error:
                    errors.append(repr(error))
    manifest["status"] = (
        "failed"
        if errors
        else ("completed" if all(r["status"] == "completed" for r in results) else "paused")
    )
    manifest["errors"] = errors
    write_json(manifest_path, manifest)
    if errors:
        raise RuntimeError("sweep failed: " + "; ".join(errors))
    return results

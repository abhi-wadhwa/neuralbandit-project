"""Independent read-only audit of the frozen reference study and execution route.

No learner runs and no original analyzer helpers are imported. Only locally
generated trusted checkpoints are loaded. Incomplete audits cannot certify final
publication, even when --allow-incomplete permits a progress receipt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = {
    "nb2_original": 0.76,
    "nb3": 0.73,
    "linucb": 0.72,
    "linear_cts": 0.73,
    "banditron": 0.57,
}


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_execution_environment(root, plan, amendment, hashes):
    """Bind and cross-check the recorded startup environment and worker transitions."""
    environment = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    required_receipts = {
        "artifacts/reference_execution_environment_20261203T084454Z.json",
        "artifacts/reference_execution_environment_20261203T084814Z.json",
    }

    def normalized(relative):
        relative = str(relative).replace("\\", "/")
        path = Path(relative)
        require(
            not path.is_absolute() and ":" not in relative and ".." not in path.parts,
            "Execution receipt path escapes the project",
        )
        require(
            (root / path).resolve().is_relative_to(root.resolve()),
            "Execution receipt path escapes the project",
        )
        return path.as_posix()

    def bind(relative):
        relative = normalized(relative)
        path = root / relative
        hashes[relative] = digest(path)
        return json.loads(path.read_text())

    paths = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "artifacts").glob("reference_execution_environment_*.json")
    )
    require(required_receipts <= set(paths), "Missing recorded execution-environment transition")
    validation_path = "artifacts/reference_acceleration_thread_startup_validation.json"
    validation = bind(validation_path)
    script_path = "scripts/reference_acceleration_thread_startup.py"
    hashes[script_path] = digest(root / script_path)
    helper_path = "scripts/reference_acceleration_transition.py"
    hashes[helper_path] = digest(root / helper_path)
    hashes["scripts/reference_acceleration_supervision.py"] = digest(
        root / "scripts/reference_acceleration_supervision.py"
    )
    plan_sha = digest(root / "artifacts/reference_v4_plan.json")
    require(
        validation["status"] == "passed"
        and validation["source_hash"] == plan["code_hash"]
        and validation["original_execution_amendment_sha256"] == amendment["actual_sha256"]
        and validation["frozen_plan_sha256"] == plan_sha
        and validation["validation_script_sha256"] == hashes[script_path]
        and validation["proposed_pre_import_environment"] == environment
        and set(validation["excluded_timing_fields"])
        == {"elapsed_seconds", "peak_rss_bytes", "rounds_per_second"},
        "Invalid startup-environment equivalence receipt",
    )
    cases = validation["records"]
    expected = {r["run_id"]: r for r in plan["expected"]}
    require(
        len(cases) == 6 and len({r["run_id"] for r in cases}) == 6,
        "Startup-equivalence case matrix differs",
    )
    require(
        sorted(r["method"] for r in cases) == sorted(["nb3", *PUBLISHED]),
        "Startup-equivalence method coverage differs",
    )
    for case in cases:
        require(
            case["run_id"] in expected
            and all(
                case[k] == expected[case["run_id"]][k]
                for k in ("config_hash", "method", "environment", "seed")
            ),
            "Startup-equivalence case identity differs",
        )
        require(
            case["all_scientific_checkpoint_fields_bitwise_equal"] is True
            and case["continue_rounds"] >= (2000 if case["method"] == "nb3" else 1000)
            and 0
            <= case["start_round"]
            < case["start_round"] + case["continue_rounds"]
            <= plan["horizon"],
            "Startup-equivalence comparison incomplete or failed",
        )
    startup = validation["observed_startup"]["single_thread"]
    require(
        startup["environment"] == environment
        and startup["threadpools_before_execution"]
        and all(pool["num_threads"] == 1 for pool in startup["threadpools_before_execution"]),
        "Validated numerical libraries did not start single-threaded",
    )
    prior = None
    verified = []
    for relative in paths:
        record = bind(relative)
        require(
            record["kind"] == "validated_pre_import_single_thread_environment"
            and record["environment"] == environment
            and record["scientific_source_hash"] == plan["code_hash"]
            and record["original_execution_amendment_sha256"] == amendment["actual_sha256"]
            and normalized(record["validation_receipt"]) == validation_path
            and record["validation_sha256"] == hashes[validation_path]
            and record["validation_script_sha256"] == hashes[script_path],
            "Execution environment differs from validated settings or identity",
        )
        transition_path = normalized(record["transition_receipt"])
        transition = bind(transition_path)
        require(
            transition["status"] == "resumed"
            and transition["source_hash"] == plan["code_hash"]
            and transition["plan_sha256"] == plan_sha
            and transition["amendment_sha256"] == amendment["actual_sha256"]
            and normalized(transition["execution_environment_receipt"]) == relative
            and transition["new_process_record"]["pid"] == record["coordinator_pid"],
            "Worker transition does not match execution-environment receipt",
        )
        require(
            transition["validated_startup_environment"]
            == {
                "environment": environment,
                "validation_receipt": record["validation_receipt"],
                "validation_sha256": hashes[validation_path],
                "validation_script_sha256": hashes[script_path],
            },
            "Transition startup settings differ from validated environment",
        )
        recovery = transition.get("kind") == "resource_recovery_resume_no_scientific_change"
        commit_model = transition.get("operational_memory_model")
        commit_budget = commit_model in {"direct_commit_budget_v1", "direct_commit_budget_v2"}
        final_gate_key = (
            "memory_gate_immediately_before_resume"
            if recovery
            else "memory_gate_immediately_before_stop"
        )
        require(
            transition["memory_gate"]["passed"] is True
            and transition[final_gate_key]["passed"] is True,
            "Transition did not pass its operational memory gate",
        )
        if recovery:
            held_path = normalized(transition["temporary_resource_hold_receipt"])
            held = bind(held_path)
            require(
                hashes[held_path] == transition["temporary_resource_hold_sha256"]
                and held["status"] == "reference_pool_stopped_for_resource_recovery"
                and held["source_hash"] == plan["code_hash"]
                and held["plan_sha256"] == plan_sha
                and held["amendment_sha256"] == amendment["actual_sha256"]
                and held["old_process_record"] == transition["old_process_record"]
                and held["verified_stop_order"] == transition["verified_stop_order"]
                and held["resume_checkpoints"] == transition["resume_checkpoints"]
                and held["recorded_rounds"] == sum(r["rounds"] for r in held["resume_checkpoints"]),
                "Resource hold and immutable restart checkpoints differ",
            )
            observer = normalized(transition["resource_observer_script"])
            require(
                observer == "scripts/reference_acceleration_recovery_observe.py",
                "Unexpected held-pool resource observer",
            )
            hashes[observer] = digest(root / observer)
            require(
                hashes[observer] == transition["resource_observer_script_sha256"],
                "Resource-observation helper changed",
            )
            if transition["memory_gate"].get("operating_rule_amendment"):
                priority = transition["operational_priority"]
                require(
                    transition["new_process_record"]["workers"] == 1
                    and priority["pid"] == record["coordinator_pid"]
                    and priority["after"] == 16384
                    and transition["memory_gate"]["required_headroom"]["commit_headroom_bytes"]
                    >= 3 * 2**30
                    and transition["memory_gate"]["minimum_observed"]["commit_headroom_bytes"]
                    >= 3 * 2**30
                    and transition[final_gate_key]["fresh_before_resume"]["commit_headroom_bytes"]
                    >= 3 * 2**30,
                    "Single-worker operating-rule amendment was not satisfied",
                )
        if commit_budget:
            count = transition["new_process_record"]["workers"]
            priorities = transition["operational_priorities"]
            require(
                count in ((4, 5, 6) if commit_model == "direct_commit_budget_v2" else (2, 3))
                and len(priorities) == count + 1
                and len({p["pid"] for p in priorities}) == count + 1
                and all(p["after"] == 16384 for p in priorities)
                and [p["pid"] for p in priorities if p["is_coordinator"]]
                == [record["coordinator_pid"]],
                "Commit-budget pool does not have the recorded BelowNormal priorities",
            )
            for gate in (transition["memory_gate"], transition[final_gate_key]):
                require(
                    gate["proposed_workers"] == count
                    and gate["minimum_commit_headroom_bytes"] >= 4 * 2**30
                    and gate["projected_post_start_commit_headroom_bytes"] >= 2 * 2**30
                    and gate["stop_commit_headroom_floor_bytes"] == 2**30,
                    "Parallel direct-commit operating budget was not satisfied",
                )
            if recovery:
                allowance = count * 500 * 2**20 + 64 * 2**20
                required_commit = max(4 * 2**30, allowance + 2 * 2**30)
                for gate in (transition["memory_gate"], transition[final_gate_key]):
                    require(
                        gate["releasable_private_commit_bytes"] == 0
                        and gate["startup_commit_allowance_bytes"] == allowance
                        and gate["minimum_projected_commit_reserve_bytes"] == 2 * 2**30
                        and gate["required_headroom"]["commit_headroom_bytes"] == required_commit
                        and gate["minimum_commit_headroom_bytes"] >= required_commit
                        and gate["projected_post_start_commit_headroom_bytes"]
                        == gate["minimum_commit_headroom_bytes"] - allowance,
                        "Held-pool recovery double-counts memory or misstates its reserve",
                    )
                require(
                    transition[final_gate_key]["fresh_before_resume"]["commit_headroom_bytes"]
                    >= transition[final_gate_key]["minimum_commit_headroom_bytes"],
                    "Held-pool recovery lacks fresh commit headroom",
                )
            observer = normalized(transition["resource_observer_script"])
            require(
                observer == "scripts/reference_acceleration_recovery_observe.py",
                "Unexpected direct-commit resource observer",
            )
            hashes[observer] = digest(root / observer)
            require(
                hashes[observer] == transition["resource_observer_script_sha256"],
                "Direct-commit observation helper changed",
            )
        if prior is not None:
            require(
                transition["old_process_record"] == prior, "Broken worker-transition process chain"
            )
        prior = transition["new_process_record"]
        stopped = {p["pid"] for p in transition["verified_stop_order"]}
        require(
            transition["old_process_record"]["pid"] in stopped and prior["pid"] not in stopped,
            "Invalid recorded stop/restart process identities",
        )
        before = {r["run_id"]: r for r in transition["checkpoint_backups"]}
        after = {r["run_id"]: r for r in transition["resume_checkpoints"]}
        require(
            before.keys() <= after.keys() <= expected.keys(),
            "Transition dropped or introduced checkpoint identities",
        )
        require(
            all(0 <= r["rounds"] <= plan["horizon"] for r in after.values())
            and all(after[k]["rounds"] >= r["rounds"] for k, r in before.items()),
            "Transition checkpoint rounds regressed",
        )
        observation_matches = [
            p
            for p in (root / "artifacts").glob("reference_resource_observation_*.json")
            if digest(p) == transition["observation_sha256"]
        ]
        require(
            len(observation_matches) == 1, "Missing or ambiguous transition resource observation"
        )
        observation = bind(observation_matches[0].relative_to(root).as_posix())
        require(
            observation["coordinator"] == transition["old_process_record"]["pid"],
            "Resource observation belongs to another coordinator",
        )
        health_path = str(
            Path(transition_path).with_name(Path(transition_path).stem + "_health.json")
        )
        health = bind(health_path)
        actual_helper = normalized(health.get("transition_script_path", helper_path))
        expected_helper = (
            "scripts/reference_acceleration_resume_held_v2.py"
            if recovery and commit_budget
            else "scripts/reference_acceleration_resume_held.py"
            if recovery
            else "scripts/reference_acceleration_commit_transition_v2.py"
            if commit_model == "direct_commit_budget_v2"
            else "scripts/reference_acceleration_commit_transition.py"
            if commit_budget
            else helper_path
        )
        require(
            actual_helper == expected_helper,
            "Unexpected worker-transition helper",
        )
        hashes[actual_helper] = digest(root / actual_helper)
        require(
            health["status"] == "passed"
            and health["all_frozen_hashes_verified"] is True
            and health["process_record"] == prior
            and health["transition_script_sha256"] == hashes[actual_helper]
            and len(health["workers"]) == prior["workers"]
            and all(
                w["parent_pid"] == prior["pid"]
                or (
                    prior["workers"] == 1
                    and w["pid"] == prior["pid"]
                    and w.get("is_coordinator") is True
                )
                for w in health["workers"]
            ),
            "Post-transition health receipt failed or differs from process identity",
        )
        if commit_budget:
            require(
                {w["pid"] for w in health["workers"]}
                == {
                    p["pid"]
                    for p in transition["operational_priorities"]
                    if not p["is_coordinator"]
                }
                and all(w["priority"] == 16384 for w in health["workers"]),
                "Post-transition worker priorities differ from the commit-budget declaration",
            )
        advanced = {r["run_id"]: r for r in health["validated_checkpoint_progress"]}
        require(
            set(health["advanced_runs"]) <= advanced.keys() <= expected.keys()
            and len(health["advanced_runs"]) >= prior["workers"]
            and all(
                advanced[k]["rounds"] > after.get(k, {"rounds": 0})["rounds"]
                for k in health["advanced_runs"]
            ),
            "Post-transition checkpoint advance is not established",
        )
        verified.append(
            {
                "environment_receipt": relative,
                "workers": prior["workers"],
                "transition_receipt": transition_path,
                "health_receipt": normalized(health_path),
            }
        )
    latest_process = bind("artifacts/reference_acceleration_process.json")
    require(
        latest_process == prior, "Latest reference process is not explained by execution provenance"
    )
    return {"status": "passed", "equivalence_cases": len(cases), "transitions": verified}


def validate_record(expected, summary, checkpoint, manifest, plan, provenance, amendment):
    """Validate one immutable snapshot; return independent metrics and world ID."""
    key = expected["run_id"]
    identity = {
        "run_id": key,
        "algorithm": expected["method"],
        "environment": expected["environment"],
        "seed": expected["seed"],
        "config_hash": expected["config_hash"],
        "code_hash": plan["code_hash"],
        "horizon": plan["horizon"],
        "track": "reference",
    }
    for name, record in [("summary", summary), ("checkpoint", checkpoint), ("manifest", manifest)]:
        for field, value in identity.items():
            require(record.get(field) == value, f"{key}: {name} {field} mismatch")
        require(
            canonical(record["config"]) == expected["config_hash"],
            f"{key}: {name} config bytes mismatch",
        )
    world = manifest["environment_manifest"]
    world_hash = canonical(world)
    require(
        all(r.get("data_hash") == world_hash for r in [summary, checkpoint, manifest]),
        f"{key}: checkpoint/summary/manifest data_hash mismatch",
    )
    require(
        world["horizon"] == plan["horizon"]
        and world["context_dim"] == 94
        and world["num_actions"] == 7,
        f"{key}: world dimensions/horizon mismatch",
    )
    require(
        world["track"] == "reference"
        and world["preprocessing_fit_scope"] == "all_contexts_transductive_reference",
        f"{key}: preprocessing track mismatch",
    )
    expected_changes = (
        []
        if expected["environment"] == "covtype_stationary"
        else list(range(500000, plan["horizon"], 500000))
    )
    require(world["change_rounds"] == expected_changes, f"{key}: change schedule mismatch")
    completed = checkpoint["completed_rounds"]
    require(0 < completed <= plan["horizon"], f"{key}: invalid checkpoint completed_rounds")
    reward = np.asarray(checkpoint["rewards"])
    regret = np.asarray(checkpoint["regrets"])
    require(
        reward.shape == regret.shape == (completed,),
        f"{key}: checkpoint length/round count mismatch",
    )
    require(np.all((reward == 0) | (reward == 1)), f"{key}: non-binary/nonfinite reward")
    require(np.array_equal(regret, 1 - reward), f"{key}: mistake identity mismatch")
    reward_sum = float(reward.sum())
    regret_sum = float(regret.sum())
    require(
        checkpoint["cumulative_reward"] == reward_sum
        and checkpoint["cumulative_regret"] == regret_sum,
        f"{key}: checkpoint accumulated totals mismatch",
    )
    complete = summary["status"] == "completed"
    if complete:
        require(
            summary["completed_rounds"] == completed == plan["horizon"],
            f"{key}: premature completed status",
        )
        require(
            summary["cumulative_reward"] == reward_sum
            and summary["cumulative_regret"] == regret_sum,
            f"{key}: final summary totals mismatch",
        )
        require(
            abs(summary["mean_reward"] - reward_sum / completed) < 1e-12,
            f"{key}: final mean reward mismatch",
        )
    else:
        require(summary["status"] in {"running", "paused"}, f"{key}: failed/unknown run status")
    if expected["method"] == "nb3":
        require(
            provenance is not None and provenance.get("run_id") == key,
            f"{key}: absent accelerated segment provenance",
        )
        segments = provenance.get("segments", [])
        require(bool(segments), f"{key}: empty accelerated segment provenance")
        origin = next(
            (t["resume_round"] for t in amendment["checkpoint_transition"] if t["run_id"] == key), 0
        )
        require(
            segments[0]["resumed_at_round"] == origin,
            f"{key}: unexplained initial execution segment",
        )
        prior_start = -1
        for segment in segments:
            start = segment["resumed_at_round"]
            require(prior_start <= start <= completed, f"{key}: invalid segment ordering/round")
            require(
                segment["backend"] == amendment["backend"]
                and segment["amendment_sha256"] == amendment["actual_sha256"],
                f"{key}: segment backend/amendment mismatch",
            )
            prior_start = start
        if complete:
            require(
                segments[-1].get("status") == "completed"
                and segments[-1].get("completed_rounds") == completed,
                f"{key}: final execution segment unverified",
            )
    metrics = {
        "run_id": key,
        "method": expected["method"],
        "environment": expected["environment"],
        "seed": expected["seed"],
        "completed_rounds": completed,
        "complete": complete,
        "cumulative_mistakes": regret_sum,
        "mean_accuracy": reward_sum / completed,
        "last_100k_accuracy": float(reward[-100000:].mean()) if complete else None,
    }
    return metrics, world_hash


def validate_paired_worlds(records):
    """Each environment/seed must use the identical evaluator world across methods."""
    worlds = defaultdict(set)
    for environment, seed, world_hash in records:
        worlds[environment, seed].add(world_hash)
    require(
        all(len(values) == 1 for values in worlds.values()), "Mismatched paired-world data hashes"
    )


def check_analysis(analysis, observed, raw_curves):
    """Recompute published table quantities without importing its analysis code."""

    def rows(name):
        with (analysis / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    reported = {r["run_id"]: r for r in rows("per_seed.csv")}
    require(set(reported) == {r["run_id"] for r in observed}, "Reported per-seed matrix mismatch")
    gaps = []
    groups = defaultdict(list)
    for row in observed:
        for metric in ["cumulative_mistakes", "mean_accuracy", "last_100k_accuracy"]:
            gaps.append(abs(float(reported[row["run_id"]][metric]) - row[metric]))
        groups[row["environment"], row["method"]].append(row)
    means = {(r["environment"], r["method"]): r for r in rows("method_means.csv")}
    require(set(means) == set(groups), "Reported method-mean matrix mismatch")
    for key, values in groups.items():
        require(int(means[key]["n_seeds"]) == 10, "Reported method seed count mismatch")
        for metric in ["cumulative_mistakes", "mean_accuracy", "last_100k_accuracy"]:
            actual = np.array([v[metric] for v in values])
            gaps.append(abs(float(means[key][metric + "_mean"]) - actual.mean()))
            gaps.append(abs(float(means[key][metric + "_sd"]) - actual.std(ddof=1)))
        if key[0] == "covtype_stationary":
            require(
                float(means[key]["source_last_100k_accuracy"]) == PUBLISHED[key[1]],
                "Published source accuracy label mismatch",
            )
            gaps.append(
                abs(
                    float(means[key]["source_difference_percentage_points"])
                    - 100 * (np.mean([v["last_100k_accuracy"] for v in values]) - PUBLISHED[key[1]])
                )
            )
    curve_rows = rows("curve_data.csv")
    expected_curve_keys = {
        (environment, method, seed, (index + 1) * 10000)
        for environment, method, seed in raw_curves
        for index in range(250)
    }
    actual_curve_keys = []
    for row in curve_rows:
        key = (row["environment"], row["method"], int(row["seed"]))
        end = int(row["round"])
        require(
            key in raw_curves and end % 10000 == 0 and 10000 <= end <= 2500000,
            "Unexpected curve identity/round",
        )
        expected_mistakes = raw_curves[key][end // 10000 - 1]
        gaps.append(abs(float(row["cumulative_mistakes"]) - expected_mistakes))
        gaps.append(
            abs(
                float(row["published_accuracy_offset_proxy"])
                - (0.93 * end - (end - expected_mistakes))
            )
        )
        actual_curve_keys.append((*key, end))
    require(
        len(actual_curve_keys) == 25000 and set(actual_curve_keys) == expected_curve_keys,
        "Incomplete or duplicate reported curves",
    )
    pairs = rows("paired_comparisons.csv")
    expected_pairs = {
        (env, method, metric)
        for env in {r["environment"] for r in observed}
        for method in PUBLISHED
        if method != "nb2_original"
        for metric in ["cumulative_mistakes", "last_100k_accuracy"]
    }
    require(
        {(p["environment"], p["other"], p["metric"]) for p in pairs} == expected_pairs
        and len(pairs) == 16,
        "Reported paired matrix mismatch",
    )
    for pair in pairs:
        env, method, metric = pair["environment"], pair["other"], pair["metric"]
        left = {v["seed"]: v[metric] for v in groups[env, "nb2_original"]}
        right = {v["seed"]: v[metric] for v in groups[env, method]}
        differences = np.array([left[s] - right[s] for s in sorted(left)])
        rng = np.random.default_rng(2026)
        samples = differences[rng.integers(0, 10, (10000, 10))].mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        gaps.extend(
            [
                abs(float(pair["mean_difference"]) - differences.mean()),
                abs(float(pair["ci_low"]) - low),
                abs(float(pair["ci_high"]) - high),
            ]
        )
    require(max(gaps, default=0) < 1e-8, f"Independent analysis discrepancy: {max(gaps)}")
    return {
        "paired_contrasts_checked": len(pairs),
        "raw_curve_points_checked": len(curve_rows),
        "maximum_absolute_discrepancy": max(gaps, default=0),
    }


def audit(args):
    from neuralbandit.config import resolve_configs
    from neuralbandit.runner import code_identity

    root = args.root.resolve()
    hashes = {}

    def read(relative):
        path = root / relative
        content = path.read_bytes()
        hashes[relative] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    plan = read("artifacts/reference_v4_plan.json")
    for relative in ["scripts/check_reference_v4.py", "scripts/check_reference_v4_tests.py"]:
        hashes[relative] = digest(root / relative)
    matching_tests = []
    for path in sorted((root / "artifacts").glob("reference_v4_independent_checker_tests*.json")):
        candidate = json.loads(path.read_text())
        if (
            candidate.get("status") == "passed"
            and candidate.get("checker_sha256") == hashes["scripts/check_reference_v4.py"]
            and candidate.get("test_script_sha256") == hashes["scripts/check_reference_v4_tests.py"]
        ):
            matching_tests.append(path)
    require(bool(matching_tests), "Independent rejection-test receipt is absent, stale, or failed")
    checker_tests = read(matching_tests[-1].relative_to(root).as_posix())
    require(
        checker_tests["status"] == "passed"
        and checker_tests["checker_sha256"] == hashes["scripts/check_reference_v4.py"]
        and checker_tests["test_script_sha256"] == hashes["scripts/check_reference_v4_tests.py"],
        "Independent rejection-test receipt is absent, stale, or failed",
    )
    config_path = root / "configs/reference_v4.yaml"
    hashes["configs/reference_v4.yaml"] = digest(config_path)
    require(
        plan["config_sha256"] == hashes["configs/reference_v4.yaml"], "Frozen config hash mismatch"
    )
    require(code_identity()["code_hash"] == plan["code_hash"], "Frozen scientific package changed")
    require(
        canonical(resolve_configs(config_path)) == plan["resolved_configs_hash"],
        "Resolved config matrix changed",
    )
    for field, relative in [
        ("orchestration_script_sha256", "scripts/reference_v4_study.py"),
        ("runner_sha256", "src/neuralbandit/runner.py"),
        ("source_contract_sha256", "docs/reproduction_contract.md"),
        ("source_pdf_sha256", "artifacts/sources/neuralbandit_1409.8191.pdf"),
    ]:
        hashes[relative] = digest(root / relative)
        require(hashes[relative] == plan[field], f"Frozen reference input changed: {relative}")
    config = yaml.safe_load(config_path.read_text())
    require(
        plan["runs"] == len(plan["expected"]) == 100
        and plan["horizon"] == 2500000
        and plan["total_rounds"] == 250000000,
        "Incorrect reference size/horizon",
    )
    expected_keys = {
        (m, e, s)
        for m in PUBLISHED
        for e in ["covtype_stationary", "covtype_abrupt"]
        for s in range(200, 210)
    }
    require(
        {(r["method"], r["environment"], r["seed"]) for r in plan["expected"]} == expected_keys,
        "Incomplete or duplicate planned matrix",
    )
    require(
        plan["published_stationary_last_100k_accuracy"] == PUBLISHED,
        "Source outcome constants differ",
    )
    require(
        config["agent"]["action_exploration"] == 0.005
        and config["agent"]["selector"]["model_exploration"] == 0.1,
        "Reference exploration settings differ",
    )
    amendment = read("artifacts/reference_v4_execution_amendment.json")
    amendment["actual_sha256"] = hashes["artifacts/reference_v4_execution_amendment.json"]
    require(
        amendment["scientific_source_hash"] == plan["code_hash"],
        "Execution scientific identity mismatch",
    )
    for relative, expected_hash in amendment["bound_files"].items():
        hashes[relative] = digest(root / relative)
        require(
            hashes[relative] == expected_hash,
            f"Execution amendment bound-file mismatch: {relative}",
        )
    environment_checks = validate_execution_environment(root, plan, amendment, hashes)
    records, worlds, missing, dataset_hashes = [], [], [], set()
    raw_curves = {}
    for expected in plan["expected"]:
        prefix = "runs/reference_v4/" + expected["run_id"] + "/"
        if not (root / prefix / "checkpoint.pt").exists():
            missing.append(expected["run_id"])
            continue
        summary = read(prefix + "summary.json")
        manifest = read(prefix + "manifest.json")
        content = (root / prefix / "checkpoint.pt").read_bytes()
        hashes[prefix + "checkpoint.pt"] = hashlib.sha256(content).hexdigest()
        checkpoint = pickle.loads(content)  # Locally generated project checkpoints only.
        del content
        provenance = (
            read(prefix + "execution_provenance.json")
            if (root / prefix / "execution_provenance.json").exists()
            else None
        )
        metrics, world_hash = validate_record(
            expected, summary, checkpoint, manifest, plan, provenance, amendment
        )
        records.append(metrics)
        if metrics["complete"]:
            raw_curves[expected["environment"], expected["method"], expected["seed"]] = np.cumsum(
                checkpoint["regrets"]
            )[9999::10000]
        worlds.append((expected["environment"], expected["seed"], world_hash))
        dataset_hashes.add(manifest["environment_manifest"]["dataset"]["array_file_sha256"])
        del checkpoint
    validate_paired_worlds(worlds)
    require(len(dataset_hashes) <= 1, "Different prepared CoverType datasets across runs")
    hashes["data/covtype/covtype_raw.npz"] = digest(root / "data/covtype/covtype_raw.npz")
    if dataset_hashes:
        require(
            dataset_hashes == {hashes["data/covtype/covtype_raw.npz"]},
            "Prepared CoverType dataset changed",
        )
    completed = [r for r in records if r["complete"]]
    all_complete = len(completed) == 100 and not missing
    analysis_checks = None
    if all_complete:
        sweep = read("runs/reference_v4/sweep_manifest.json")
        require(
            sweep["status"] == "completed" and not sweep.get("errors"),
            "Full sweep has no completed/error-free manifest",
        )
        analysis = root / "artifacts/reference_v4_analysis"
        analysis_checks = check_analysis(analysis, completed, raw_curves)
        for name in [
            "per_seed.csv",
            "method_means.csv",
            "paired_comparisons.csv",
            "curve_data.csv",
            "integrity.json",
        ]:
            relative = "artifacts/reference_v4_analysis/" + name
            hashes[relative] = digest(root / relative)
    require(
        all_complete or args.allow_incomplete,
        f"Reference incomplete: {len(completed)}/100 complete, {len(records)} checkpoints, {len(missing)} unstarted",
    )
    return {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "status": "passed" if all_complete else "incomplete_progress_only",
        "publication_gate_passed": all_complete,
        "planned_runs": 100,
        "completed_runs": len(completed),
        "checked_checkpoints": len(records),
        "missing_checkpoint_runs": len(missing),
        "planned_rounds": 250000000,
        "checkpoint_rounds_observed": sum(r["completed_rounds"] for r in records),
        "scientific_source_hash": plan["code_hash"],
        "execution_backend": amendment["backend"],
        "execution_environment_checks": environment_checks,
        "input_sha256": hashes,
        "independent_metrics": records,
        "analysis_checks": analysis_checks,
        "limits": [
            "Partial snapshot metrics cannot establish full reproduction",
            "Numerical source targets are rounded stationary outcomes; horizon is figure-inferred",
            "Checks bind recorded provenance and numerical outputs; they are not a proof of all backend trajectories",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/reference_v4_independent_validation.json"
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new audit output path; do not overwrite a prior receipt")
    receipt = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: receipt[k]
                for k in [
                    "status",
                    "publication_gate_passed",
                    "completed_runs",
                    "checked_checkpoints",
                    "checkpoint_rounds_observed",
                    "analysis_checks",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()

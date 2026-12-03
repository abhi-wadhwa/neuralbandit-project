"""Deterministic rejection tests for the independent reference gate; no learners."""

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_reference_v4 import (
    canonical,
    digest,
    validate_execution_environment,
    validate_paired_worlds,
    validate_record,
)


def fixture():
    config = {"fixture": True, "horizon": 10}
    expected = {
        "run_id": "fixture",
        "method": "nb3",
        "environment": "covtype_stationary",
        "seed": 200,
        "config_hash": canonical(config),
    }
    plan = {"code_hash": "fixture-source", "horizon": 10}
    world = {
        "horizon": 10,
        "context_dim": 94,
        "num_actions": 7,
        "track": "reference",
        "preprocessing_fit_scope": "all_contexts_transductive_reference",
        "change_rounds": [],
    }
    common = {
        "run_id": "fixture",
        "algorithm": "nb3",
        "environment": "covtype_stationary",
        "seed": 200,
        "config_hash": expected["config_hash"],
        "code_hash": plan["code_hash"],
        "horizon": 10,
        "track": "reference",
        "config": config,
        "data_hash": canonical(world),
    }
    summary = {
        **common,
        "status": "completed",
        "completed_rounds": 10,
        "cumulative_reward": 6.0,
        "cumulative_regret": 4.0,
        "mean_reward": 0.6,
    }
    rewards = np.array([1.0] * 6 + [0.0] * 4)
    checkpoint = {
        **common,
        "completed_rounds": 10,
        "rewards": rewards,
        "regrets": 1 - rewards,
        "cumulative_reward": 6.0,
        "cumulative_regret": 4.0,
    }
    manifest = {**common, "environment_manifest": world}
    amendment = {
        "backend": "fixture-backend",
        "actual_sha256": "fixture-amendment",
        "checkpoint_transition": [],
    }
    provenance = {
        "run_id": "fixture",
        "segments": [
            {
                "resumed_at_round": 0,
                "backend": amendment["backend"],
                "amendment_sha256": amendment["actual_sha256"],
                "status": "completed",
                "completed_rounds": 10,
            }
        ],
    }
    return [expected, summary, checkpoint, manifest, plan, provenance, amendment]


def must_reject(name, arguments, expected_message):
    try:
        validate_record(*arguments)
    except ValueError as error:
        assert expected_message in str(error), str(error)
    else:
        raise AssertionError(f"Accepted invalid fixture: {name}")
    return name


def environment_rejection_checks():
    root = Path(__file__).resolve().parents[1]
    relatives = {
        "artifacts/reference_v4_plan.json",
        "artifacts/reference_acceleration_process.json",
        "artifacts/reference_acceleration_thread_startup_validation.json",
        "scripts/reference_acceleration_thread_startup.py",
        "scripts/reference_acceleration_transition.py",
        "scripts/reference_acceleration_supervision.py",
        "scripts/reference_acceleration_resume_held.py",
        "scripts/reference_acceleration_resume_held_v2.py",
        "scripts/reference_acceleration_recovery_observe.py",
        "scripts/reference_acceleration_commit_transition.py",
        "scripts/reference_acceleration_commit_transition_v2.py",
        "artifacts/reference_acceleration_20261203T0912_resource_hold.json",
        "artifacts/reference_acceleration_20261203T1042_resource_hold.json",
    }
    for pattern in [
        "reference_execution_environment_*.json",
        "reference_worker_transition_0*.json",
        "reference_resource_observation_*.json",
    ]:
        relatives.update(p.relative_to(root).as_posix() for p in (root / "artifacts").glob(pattern))
    plan = json.loads((root / "artifacts/reference_v4_plan.json").read_text())
    amendment = {"actual_sha256": digest(root / "artifacts/reference_v4_execution_amendment.json")}
    environment_file = "artifacts/reference_execution_environment_20261203T084814Z.json"
    transition_file = "artifacts/reference_worker_transition_02.json"
    health_file = "artifacts/reference_worker_transition_02_health.json"

    def update(directory, relative, change):
        path = directory / relative
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def failed_equivalence(directory):
        relative = "artifacts/reference_acceleration_thread_startup_validation.json"
        update(
            directory,
            relative,
            lambda v: v["records"][0].update(all_scientific_checkpoint_fields_bitwise_equal=False),
        )
        new_hash = digest(directory / relative)
        for path in (directory / "artifacts").glob("reference_execution_environment_*.json"):
            update(
                directory,
                path.relative_to(directory),
                lambda v: v.update(validation_sha256=new_hash),
            )
        for suffix in ["01", "02"]:
            update(
                directory,
                f"artifacts/reference_worker_transition_{suffix}.json",
                lambda v: v["validated_startup_environment"].update(validation_sha256=new_hash),
            )

    cases = [
        (
            "missing latest environment transition rejected",
            lambda d: sorted((d / "artifacts").glob("reference_execution_environment_*.json"))[
                -1
            ].unlink(),
        ),
        (
            "unvalidated thread setting rejected",
            lambda d: update(
                d, environment_file, lambda v: v["environment"].update(OPENBLAS_NUM_THREADS="2")
            ),
        ),
        (
            "missing historical environment receipt rejected",
            lambda d: (
                d / "artifacts/reference_execution_environment_20261203T084454Z.json"
            ).unlink(),
        ),
        (
            "execution receipt path traversal rejected",
            lambda d: update(
                d, environment_file, lambda v: v.update(transition_receipt="../outside.json")
            ),
        ),
        ("failed equivalence evidence rejected despite refreshed hashes", failed_equivalence),
        (
            "broken transition process chain rejected",
            lambda d: update(d, transition_file, lambda v: v["old_process_record"].update(pid=999)),
        ),
        (
            "failed operational memory gate rejected",
            lambda d: update(d, transition_file, lambda v: v["memory_gate"].update(passed=False)),
        ),
        (
            "failed post-transition health receipt rejected",
            lambda d: update(d, health_file, lambda v: v.update(all_frozen_hashes_verified=False)),
        ),
        (
            "missing checkpoint advance rejected",
            lambda d: update(d, health_file, lambda v: v.update(advanced_runs=[])),
        ),
        (
            "unvalidated resource-hold checkpoint count rejected",
            lambda d: update(
                d,
                "artifacts/reference_acceleration_20261203T0912_resource_hold.json",
                lambda v: v.update(recorded_rounds=1),
            ),
        ),
        (
            "single-worker restart without BelowNormal priority rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_03.json",
                lambda v: v["operational_priority"].update(after=32),
            ),
        ),
        (
            "insufficient commit under amended operating rule rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_03.json",
                lambda v: v["memory_gate"]["minimum_observed"].update(commit_headroom_bytes=2**30),
            ),
        ),
        (
            "unidentified in-process single worker rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_03_health.json",
                lambda v: v["workers"][0].update(is_coordinator=False),
            ),
        ),
        (
            "parallel worker without BelowNormal priority rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_04.json",
                lambda v: v["operational_priorities"][1].update(after=32),
            ),
        ),
        (
            "parallel startup below sustained commit budget rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_04.json",
                lambda v: v["memory_gate"].update(minimum_commit_headroom_bytes=3 * 2**30),
            ),
        ),
        (
            "parallel startup below projected commit reserve rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_04.json",
                lambda v: v["memory_gate"].update(projected_post_start_commit_headroom_bytes=2**30),
            ),
        ),
        (
            "parallel post-start priority mismatch rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_04_health.json",
                lambda v: v["workers"][0].update(priority=32),
            ),
        ),
        (
            "expanded parallel rule outside its worker range rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_05.json",
                lambda v: v["new_process_record"].update(workers=3),
            ),
        ),
        (
            "expanded parallel rule with insufficient reserve rejected",
            lambda d: update(
                d,
                "artifacts/reference_worker_transition_05.json",
                lambda v: v["memory_gate_immediately_before_stop"].update(
                    projected_post_start_commit_headroom_bytes=2**30
                ),
            ),
        ),
    ]
    cases.extend(
        [
            (
                "parallel recovery cannot count already released process memory",
                lambda d: update(
                    d,
                    "artifacts/reference_worker_transition_06.json",
                    lambda v: v["memory_gate"].update(releasable_private_commit_bytes=500 * 2**20),
                ),
            ),
            (
                "parallel recovery reserve arithmetic must match observed headroom",
                lambda d: update(
                    d,
                    "artifacts/reference_worker_transition_06.json",
                    lambda v: v["memory_gate"].update(
                        projected_post_start_commit_headroom_bytes=99 * 2**30
                    ),
                ),
            ),
            (
                "parallel recovery requires its separately versioned helper",
                lambda d: update(
                    d,
                    "artifacts/reference_worker_transition_06_health.json",
                    lambda v: v.update(
                        transition_script_path="scripts/reference_acceleration_resume_held.py"
                    ),
                ),
            ),
            (
                "parallel recovery cannot omit its resource-hold receipt",
                lambda d: (
                    d / "artifacts/reference_acceleration_20261203T1042_resource_hold.json"
                ).unlink(),
            ),
        ]
    )
    checks = []
    for name, mutate in [("valid complete startup/transition provenance accepted", None), *cases]:
        with TemporaryDirectory(prefix="reference-provenance-tests-") as temporary:
            directory = Path(temporary)
            for relative in relatives:
                (directory / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / relative, directory / relative)
            if mutate is None:
                hashes = {}
                result = validate_execution_environment(directory, plan, amendment, hashes)
                expected_transitions = len(
                    list((root / "artifacts").glob("reference_execution_environment_*.json"))
                )
                assert (
                    result["status"] == "passed"
                    and len(result["transitions"]) == expected_transitions
                )
                assert (
                    environment_file in hashes
                    and transition_file in hashes
                    and health_file in hashes
                )
            else:
                mutate(directory)
                try:
                    validate_execution_environment(directory, plan, amendment, {})
                except (ValueError, FileNotFoundError):
                    pass
                else:
                    raise AssertionError(f"Accepted invalid execution provenance: {name}")
            checks.append(name)
    return checks


def main():
    import hashlib

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "artifacts/reference_v4_independent_checker_tests.json",
    )
    cli = parser.parse_args()
    if cli.output.exists():
        raise FileExistsError(
            "Choose a new rejection-test receipt path; preserve existing receipts"
        )

    checks = []
    metrics, _ = validate_record(*fixture())
    assert metrics["cumulative_mistakes"] == 4 and metrics["mean_accuracy"] == 0.6
    checks.append("valid deterministic metrics accepted")
    for field in ["code_hash", "config_hash", "run_id", "seed"]:
        args = fixture()
        args[2][field] = "changed"
        checks.append(
            must_reject(
                f"changed checkpoint {field} rejected", args, f"checkpoint {field} mismatch"
            )
        )
    args = fixture()
    args[2]["data_hash"] = "different-world"
    checks.append(must_reject("checkpoint world mismatch rejected", args, "data_hash mismatch"))
    args = fixture()
    args[5] = None
    checks.append(
        must_reject(
            "absent accelerated provenance rejected", args, "absent accelerated segment provenance"
        )
    )
    args = fixture()
    args[5]["segments"][-1]["completed_rounds"] = 9
    checks.append(
        must_reject(
            "incomplete terminal execution segment rejected",
            args,
            "final execution segment unverified",
        )
    )
    args = fixture()
    args[2]["completed_rounds"] = 9
    checks.append(
        must_reject(
            "partial checkpoint mislabeled full rejected",
            args,
            "checkpoint length/round count mismatch",
        )
    )
    args = fixture()
    args[2]["rewards"][0] = np.nan
    checks.append(must_reject("nonfinite reward rejected", args, "non-binary/nonfinite reward"))
    try:
        validate_paired_worlds([("stationary", 200, "world-one"), ("stationary", 200, "world-two")])
    except ValueError as error:
        assert "Mismatched paired-world" in str(error)
    else:
        raise AssertionError("Different paired worlds accepted")
    checks.append("cross-method paired-world mismatch rejected")
    args = deepcopy(fixture())
    args[1].update(status="running", completed_rounds=0)
    args[2].update(
        completed_rounds=5,
        rewards=np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
        regrets=np.array([0.0, 0.0, 1.0, 1.0, 1.0]),
        cumulative_reward=2.0,
        cumulative_regret=3.0,
    )
    args[5]["segments"][0].pop("completed_rounds")
    args[5]["segments"][0].pop("status")
    metrics, _ = validate_record(*args)
    assert not metrics["complete"] and metrics["last_100k_accuracy"] is None
    checks.append("valid partial snapshot has no final-window outcome")
    checks.extend(environment_rejection_checks())
    report = {
        "status": "passed",
        "scope": "Synthetic scientific-state fixtures and copied operational-provenance rejection fixtures; no scientific experiments",
        "checks": checks,
        "checker_sha256": hashlib.sha256(
            Path(__file__).with_name("check_reference_v4.py").read_bytes()
        ).hexdigest(),
        "test_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    out = cli.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

"""Check reference analysis against synthetic fixtures, never research observations."""

import csv
import json
from pathlib import Path

import numpy as np
import reference_v4_study as study

from neuralbandit.checkpoint import save_checkpoint, write_json


def main():
    base = study.ROOT / "runs/reference_v4_analyzer_smoke"
    if base.exists():
        raise FileExistsError("Do not overwrite the analyzer smoke record")
    base.mkdir(parents=True)
    plan = {
        "expected": [],
        "environments": ["covtype_stationary", "covtype_abrupt"],
        "seeds": [1, 2],
        "horizon": 100000,
        "total_rounds": 2000000,
        "code_hash": "test_fixture_not_research_evidence",
    }
    for env in plan["environments"]:
        for m, method in enumerate(study.METHODS):
            rewards = np.tile(np.array([1.0] * (m + 2) + [0.0] * (8 - m)), 10000)
            for seed in plan["seeds"]:
                name = f"fixture_{env}_{method}_{seed}"
                directory = base / name
                directory.mkdir()
                record = {
                    "run_id": name,
                    "config_hash": "test-fixture",
                    "method": method,
                    "environment": env,
                    "seed": seed,
                }
                plan["expected"].append(record)
                summary = {
                    "status": "completed",
                    "completed_rounds": 100000,
                    "code_hash": plan["code_hash"],
                    "config_hash": "test-fixture",
                    "cumulative_regret": float((1 - rewards).sum()),
                    "elapsed_seconds": 1.0,
                    "peak_rss_bytes": 100,
                }
                write_json(directory / "summary.json", summary)
                save_checkpoint(
                    directory / "checkpoint.pt",
                    {"schema_version": 1, "rewards": rewards, "regrets": 1 - rewards},
                )
    write_json(base / "fixture_plan.json", plan)
    study.PLAN = base / "fixture_plan.json"
    study.OUTPUT = base
    study.checked_plan = lambda: (plan, [])
    study.analyze(base / "analysis")
    with (base / "analysis/method_means.csv").open(newline="") as stream:
        means = list(csv.DictReader(stream))
    assert len(means) == 10
    for row in means:
        expected_accuracy = (study.METHODS.index(row["method"]) + 2) / 10
        assert abs(float(row["last_100k_accuracy_mean"]) - expected_accuracy) < 1e-12
        assert float(row["last_100k_accuracy_sd"]) == 0
        assert float(row["cumulative_mistakes_mean"]) == 100000 * (1 - expected_accuracy)
    first = base / plan["expected"][0]["run_id"] / "summary.json"
    original = json.loads(first.read_text())
    changed = {**original, "status": "paused"}
    write_json(first, changed)
    try:
        study.analyze(base / "should_reject_incomplete")
    except ValueError as error:
        assert "Incomplete planned run" in str(error)
    else:
        raise AssertionError("Incomplete cohort was accepted")
    write_json(first, {**original, "config_hash": "changed"})
    try:
        study.analyze(base / "should_reject_config_change")
    except ValueError as error:
        assert "Run identity differs" in str(error)
    else:
        raise AssertionError("Changed scientific configuration was accepted")
    write_json(first, original)
    receipt = {
        "status": "passed",
        "scope": "Synthetic deterministic fixtures only; no bandit training and no scientific result",
        "checks": [
            "20 fixture observations / 10 group means",
            "known accuracy and mistake totals",
            "zero SD for identical fixtures",
            "incomplete matrix rejected",
            "changed config hash rejected",
        ],
        "script": Path(__file__).name,
    }
    write_json(study.ROOT / "artifacts/reference_v4_analyzer_validation.json", receipt)
    (base / "analysis/results.md").write_text(
        "Synthetic analyzer test fixtures only; never cite as experimental evidence.\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

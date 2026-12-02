from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from neuralbandit.analysis import ReportValidationError, generate_report, verify_report
from neuralbandit.analysis.aggregate import discover_runs
from neuralbandit.analysis.statistics import paired_bootstrap


def make_run(
    root,
    algorithm="nb2_original",
    seed=100,
    reward=55.0,
    *,
    horizon=100,
    track="extension",
    environment="synthetic_irregular",
    data_hash=None,
    code_hash="code1",
    experiment="evaluation",
):
    run_id = f"{experiment}_{track}_{environment}_{algorithm}_{seed}"
    path = root / run_id
    path.mkdir(parents=True)
    summary = {
        "status": "completed",
        "run_id": run_id,
        "seed": seed,
        "algorithm": algorithm,
        "environment": environment,
        "track": track,
        "horizon": horizon,
        "cumulative_reward": reward,
        "cumulative_regret": 23.0,
        "regret_kind": "pseudo_regret",
        "elapsed_seconds": 2.0,
        "rounds_per_second": horizon / 2,
        "config_hash": f"config_{algorithm}",
        "code_hash": code_hash,
        "data_hash": data_hash or f"data_{seed}",
        "environment_config_hash": "same_env",
        "config": {
            "experiment": experiment,
            "environment": {"name": "synthetic", "family": "irregular"},
            "agent": {
                "name": "neuralbandit2",
                "selector": {"kind": "exp3" if algorithm == "nb2_original" else "discounted_exp3"},
            },
        },
    }
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "round",
                "cumulative_reward",
                "cumulative_regret",
                "mean_reward",
                "window_reward",
                "selector_entropy",
                "elapsed_seconds",
                "regime_id",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "round": horizon,
                "cumulative_reward": reward,
                "cumulative_regret": 23.0,
                "mean_reward": reward / horizon,
                "window_reward": reward / horizon,
                "selector_entropy": 0.3,
                "elapsed_seconds": 2.0,
                "regime_id": 0,
            }
        )
    return summary


def manifest(root, summaries):
    expected = [
        {k: s[k] for k in ("run_id", "seed", "algorithm", "environment", "config_hash")}
        for s in summaries
    ]
    (root / "sweep_manifest.json").write_text(json.dumps({"expected": expected}), encoding="utf-8")


def test_paired_bootstrap_uses_differences_not_unpaired_samples():
    baseline = {1: 1000.0, 2: 100.0, 3: 10.0}
    candidate = {1: 1005.0, 2: 105.0, 3: 15.0}
    result = paired_bootstrap(baseline, candidate)
    assert result["mean_difference"] == 5
    assert result["confidence_interval"] == [5, 5]
    assert result["n_pairs"] == 3


def test_single_seed_has_no_interval():
    result = paired_bootstrap({1: 4}, {1: 7})
    assert result["confidence_interval"] is None
    assert result["bootstrap_samples"] == 0


def test_seed_mismatch_is_not_silently_paired():
    with pytest.raises(ValueError, match="identical seed"):
        paired_bootstrap({1: 4, 2: 5}, {2: 8})
    result = paired_bootstrap({1: 4, 2: 5}, {2: 8}, require_identical_seeds=False)
    assert result["excluded_baseline_seeds"] == [1]


def test_manifest_missing_run_fails_closed(tmp_path):
    root = tmp_path / "runs"
    summary = make_run(root)
    missing = dict(summary, run_id="absent", seed=101)
    manifest(root, [summary, missing])
    with pytest.raises(ReportValidationError, match="Required run missing"):
        discover_runs([root])
    records, warnings, _ = discover_runs([root], allow_incomplete=True)
    assert len(records) == 1
    assert any("Required run missing" in w for w in warnings)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("horizon", 200, "Mixed horizon"),
        ("regret_kind", "mistakes", "Mixed regret_kind"),
        ("code_hash", "other", "Mixed code_hash"),
        ("data_hash", "different_data", "data_hash mismatch"),
        ("environment_config_hash", "other_env", "Mixed environment_config_hash"),
    ],
)
def test_rejects_incomparable_paired_runs(tmp_path, field, value, match):
    root = tmp_path / "runs"
    a = make_run(root)
    b = make_run(root, "nb2_discounted_h1000", horizon=value if field == "horizon" else 100)
    b[field] = value
    (root / b["run_id"] / "summary.json").write_text(json.dumps(b), encoding="utf-8")
    manifest(root, [a, b])
    with pytest.raises(ReportValidationError, match=match):
        discover_runs([root], allow_incomplete=True)


def test_nonfinite_metrics_rejected_even_when_incomplete_allowed(tmp_path):
    root = tmp_path / "runs"
    a = make_run(root)
    file = root / a["run_id"] / "metrics.csv"
    text = file.read_text().replace("0.3", "nan")
    file.write_text(text)
    manifest(root, [a])
    with pytest.raises(ReportValidationError, match="nonfinite"):
        discover_runs([root], allow_incomplete=True)


def test_mixed_tracks_can_have_different_horizons(tmp_path):
    root = tmp_path / "runs"
    a = make_run(root)
    b = make_run(root, track="reference", horizon=200)
    manifest(root, [a, b])
    records, warnings, _ = discover_runs([root])
    assert len(records) == 2
    assert not warnings


def test_duplicates_are_not_extra_replicates(tmp_path):
    root = tmp_path / "runs"
    a = make_run(root)
    make_run(root / "nested")
    manifest(root, [a])
    with pytest.raises(ReportValidationError, match="Duplicate run_id"):
        discover_runs([root])


def test_report_is_reproducible_and_detects_tampering(tmp_path):
    root = tmp_path / "runs"
    summaries = []
    for seed, base in ((100, 51), (101, 54), (102, 58)):
        summaries.extend(
            [
                make_run(root, seed=seed, reward=base),
                make_run(root, "nb2_discounted_h1000", seed, base + 4),
            ]
        )
    manifest(root, summaries)
    output = tmp_path / "report"
    result = generate_report([root], output)
    assert result["n_completed_runs"] == 6
    assert result["complete_declared_matrix"]
    assert result["evidence_level"] == "pilot_or_partial"
    assert result["paired_comparisons"][0]["confidence_interval"] == [4, 4]
    assert verify_report(output)["valid"]
    with pytest.raises(FileExistsError):
        generate_report([root], output)
    file = output / "per_seed.csv"
    file.write_text(file.read_text() + "tamper")
    check = verify_report(output)
    assert not check["valid"]
    assert any("checksum mismatch: per_seed.csv" in e for e in check["errors"])


def test_source_tamper_detected(tmp_path):
    root = tmp_path / "runs"
    a = make_run(root)
    manifest(root, [a])
    output = tmp_path / "report"
    generate_report([root], output)
    path = root / a["run_id"] / "summary.json"
    path.write_text(path.read_text() + " ")
    assert any("Source checksum mismatch" in e for e in verify_report(output)["errors"])


def test_invalid_diagnostics_are_not_silently_plotted(tmp_path):
    root = tmp_path / "runs"
    a = make_run(root)
    manifest(root, [a])
    np.savez(
        root / a["run_id"] / "diagnostics.npz",
        rounds=np.array([100]),
        model_probabilities=np.array([[0.9, 0.9]]),
    )
    with pytest.raises(ReportValidationError, match="Invalid diagnostic model probabilities"):
        generate_report([root], tmp_path / "report")


def test_adaptation_aggregates_within_run_and_preserves_censoring(tmp_path):
    from neuralbandit.analysis.adaptation import aggregate_adaptation

    root = tmp_path / "runs"
    a = make_run(root, horizon=20000)
    a["change_events"] = [
        {
            "round": 5000,
            "post_change_regret": 500,
            "post_change_window_rounds": 5000,
            "recovery_applicable": True,
            "recovery_censored": False,
            "recovery_round": 8000,
        },
        {
            "round": 10000,
            "post_change_regret": 700,
            "post_change_window_rounds": 5000,
            "recovery_applicable": True,
            "recovery_censored": True,
            "recovery_round": None,
        },
    ]
    (root / a["run_id"] / "summary.json").write_text(json.dumps(a))
    manifest(root, [a])
    records, _, _ = discover_runs([root])
    raw, per_seed = aggregate_adaptation(records)
    assert len(raw) == 2 and len(per_seed) == 1
    assert per_seed[0]["recovered_fraction"] == 0.5
    assert per_seed[0]["recovery_time_mean_observed_only"] == 3000
    assert per_seed[0]["post_change_regret_per_round"] == 0.12


def test_combined_evaluation_ablations_remain_separate(tmp_path):
    root = tmp_path / "runs"
    summaries = []
    for experiment in ("evaluation", "ablations"):
        for method in ("nb2_original", "nb2_discounted", "nb2_small_original"):
            s = make_run(root, method, experiment=experiment)
            # A no-forgetting tuning winner and a small committee are both EXP3,
            # but neither replaces the explicitly named original comparator.
            s["config"]["agent"]["selector"]["kind"] = "exp3"
            s["config"]["selection_applied"] = method == "nb2_discounted"
            (root / s["run_id"] / "summary.json").write_text(json.dumps(s))
            summaries.append(s)
    manifest(root, summaries)
    output = tmp_path / "report"
    result = generate_report([root], output)
    assert len(result["groups"]) == 6
    assert len(result["paired_comparisons"]) == 4
    assert all(c["baseline"] == "nb2_original" for c in result["paired_comparisons"])
    primary = [c for c in result["paired_comparisons"] if c["primary_candidate"]]
    assert len(primary) == 1
    assert (primary[0]["experiment"], primary[0]["candidate"]) == ("evaluation", "nb2_discounted")
    assert len([p for p in result["figures"] if p.startswith("figures/curves_")]) == 2
    assert verify_report(output)["valid"]


@pytest.mark.parametrize(
    "track,partial", [("pilot", False), ("tuning", False), ("reference", True)]
)
def test_long_exploratory_design_is_never_evaluation_evidence(
    tmp_path, monkeypatch, track, partial
):
    monkeypatch.setattr("neuralbandit.analysis.report.make_plots", lambda *_: [])
    root = tmp_path / "runs"
    summaries = []
    for seed in range(10):
        s = make_run(root, seed=seed, horizon=200000, track=track)
        s["config"]["reference_partial"] = partial
        (root / s["run_id"] / "summary.json").write_text(json.dumps(s))
        summaries.append(s)
    manifest(root, summaries)
    result = generate_report([root], tmp_path / "report")
    assert result["evidence_level"] == "pilot_or_partial"
    assert any("remain exploratory" in w for w in result["warnings"])


def test_ambiguous_unlabelled_original_still_fails(tmp_path):
    root = tmp_path / "runs"
    summaries = []
    for method in ("custom_full", "custom_small"):
        s = make_run(root, method)
        s["config"]["agent"]["selector"]["kind"] = "exp3"
        (root / s["run_id"] / "summary.json").write_text(json.dumps(s))
        summaries.append(s)
    manifest(root, summaries)
    with pytest.raises(ReportValidationError, match="Multiple original"):
        generate_report([root], tmp_path / "report")

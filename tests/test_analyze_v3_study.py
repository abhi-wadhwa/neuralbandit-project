"""Frozen selection rule and full artifact wiring; no final-cohort inspection."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from neuralbandit.analysis.aggregate import discover_runs, sha256
from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import execute_sweep

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "analyze_methodology_study", ROOT / "scripts/analyze_methodology_study.py"
)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
sys.modules.setdefault("analyze_methodology_study", helper)
spec = importlib.util.spec_from_file_location("v3_analysis", ROOT / "scripts/analyze_v3_study.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def selection_rows(values):
    return [
        dict(algorithm=label, environment=env, seed=seed, regret=regret, horizon=100)
        for label, envs in values.items()
        for env, regrets in envs.items()
        for seed, regret in enumerate(regrets)
    ]


def test_selection_equal_weights_environments_not_observations():
    rows = selection_rows(
        {
            "anchor": {"a": [80], "b": [80, 80, 80]},
            "one": {"a": [10], "b": [70, 70, 70]},
            "two": {"a": [60], "b": [30, 30, 30]},
        }
    )
    result = analysis.select_candidate(rows, "anchor", ("one", "two"))
    assert result["candidate"] == "one"
    assert result["selected_score"] == pytest.approx(0.4)


def test_selection_ties_lexicographic_and_anchor_requires_strict_improvement():
    rows = selection_rows({"anchor": {"e": [60]}, "z": {"e": [40]}, "a": {"e": [40]}})
    assert analysis.select_candidate(rows, "anchor", ("z", "a"))["candidate"] == "a"
    rows = selection_rows({"anchor": {"e": [40]}, "z": {"e": [40]}, "a": {"e": [50]}})
    result = analysis.select_candidate(rows, "anchor", ("z", "a"))
    assert result["candidate"] is None and not result["eligible"]


def test_selection_rejects_unmatched_coverage():
    rows = selection_rows({"anchor": {"e": [60, 60]}, "a": {"e": [40]}})
    with pytest.raises(ValueError, match="coverage"):
        analysis.select_candidate(rows, "anchor", ("a",))


def test_control_dedup_and_secondary_counts():
    assert analysis.opposite_weighting("normalized_bce_hidden") == "unweighted_bce_hidden"
    assert len(analysis.final_methods("normalized_mse", "v2_marginal")) == 4
    assert len(analysis.final_pairs("normalized_mse", "v2_marginal")) * 2 - 1 == 9
    assert len(analysis.final_methods("unweighted_bce_hidden", "v2_marginal")) == 5
    assert len(analysis.final_pairs("unweighted_bce_hidden", "v2_marginal")) * 2 - 1 == 13


def test_source_snapshot_detects_byte_changes(tmp_path):
    package = tmp_path / "src/neuralbandit"
    package.mkdir(parents=True)
    (package / "runner.py").write_text("x=1")
    (tmp_path / "pyproject.toml").write_text("project")
    (tmp_path / "uv.lock").write_text("lock")
    before, _ = analysis.snapshot_identity(tmp_path)
    (package / "runner.py").write_text("x=2")
    after, _ = analysis.snapshot_identity(tmp_path)
    assert before != after


def test_scientific_contract_allows_phase_identity_but_not_changed_horizon_or_logging():
    config = resolve_configs(ROOT / "configs/development_v3.yaml")[0]
    original = analysis.scientific_config_hash(config)
    changed = copy.deepcopy(config)
    changed["experiment"] = "final"
    changed["track"] = "extension"
    changed["seeds"] = [9999]
    changed["agent"]["label"] = "other"
    assert analysis.scientific_config_hash(changed) == original
    changed["horizon"] += 1
    assert analysis.scientific_config_hash(changed) != original
    changed = copy.deepcopy(config)
    changed["logging"]["interval"] += 1
    assert analysis.scientific_config_hash(changed) != original


def test_wrong_selection_file_fails_before_opening_final_runs(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps({"schema_version": 1, "status": "frozen_development_selection"})
    )
    plan = dict(
        analysis_script_sha256="unused",
        analysis_helper_hashes={},
        analysis_protocol_sha256="unused",
        selection_sha256="wrong",
        regret_pairs=[],
        baseline="v2_marginal",
        primary_method="normalized_mse",
        primary_environment="synthetic_irregular",
        secondary_holm_family=9,
    )
    planfile = tmp_path / "plan.json"
    planfile.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="selection file differs"):
        analysis.analyze(
            [tmp_path / "does_not_exist"],
            tmp_path / "report",
            "final",
            "v2_marginal",
            planfile,
            tmp_path,
            selection_path=selection,
        )
    assert not (tmp_path / "report").exists()


def test_full_v3_smoke_validates_step_accumulators_and_emits_no_selection(tmp_path):
    configs = resolve_configs(ROOT / "configs/development_v3.yaml")
    configs = [
        c
        for c in configs
        if c["seeds"] == [5000] and c["environment"]["label"] == "synthetic_stationary"
    ]
    for c in configs:
        c["experiment"] = "unit_test_v3_analysis"
        c["track"] = "smoke"
        c["seeds"] = [4900]
        c["horizon"] = 4
        c["logging"]["interval"] = 1
        c["logging"]["checkpoint_interval"] = 4
    execute_sweep(configs, tmp_path / "runs")
    snapshot = ROOT / "artifacts/v3_source_snapshot"
    source, mapping = analysis.snapshot_identity(snapshot)
    plan = dict(
        code_hash=source,
        source_files=mapping,
        resolved_configs_hash=canonical_hash(configs),
        runs=10,
        rounds=40,
        seeds=[4900],
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    result = analysis.analyze(
        [tmp_path / "runs"], tmp_path / "report", "smoke", "v2_marginal", plan_path, snapshot
    )
    assert result["n_runs"] == 10
    assert result["selection"] is None and result["primary"] is None
    assert (tmp_path / "report/model_step_diagnostics.csv").is_file()
    assert not (tmp_path / "report/selection.json").exists()
    records, _, provenance = discover_runs([tmp_path / "runs"])
    records[0].summary["algorithm"] = "mislabeled"
    with pytest.raises(ValueError, match="metadata"):
        analysis.validate_plan(records, provenance, plan, snapshot, "smoke", "v2_marginal")
    assert sha256(tmp_path / "report/review.json")

"""Portability checks do not modify the historical scientific contract."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "submission_repro", ROOT / "scripts/reproduce_submission.py"
)
repro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repro)


def test_windows_recorded_paths_relocate_without_touching_original(tmp_path):
    mapping = repro.RootMap(r"C:\original\project", tmp_path)
    assert (
        mapping.archived(r"C:\original\project\runs\a\summary.json")
        == tmp_path / "runs/a/summary.json"
    )
    assert (
        mapping.archived("c:/ORIGINAL/project/runs/a/summary.json")
        == tmp_path / "runs/a/summary.json"
    )
    for bad in [
        r"C:\original\project-other\file",
        r"C:\original\project\..\private",
        "D:/elsewhere/file",
    ]:
        with pytest.raises(ValueError):
            mapping.archived(bad)


def test_posix_mapping_and_local_factory(tmp_path):
    mapping = repro.RootMap("/old/project", tmp_path)
    assert mapping("/old/project/runs/a") == tmp_path / "runs/a"
    assert mapping(tmp_path / "output") == tmp_path / "output"
    with pytest.raises(ValueError):
        mapping("/unrelated/private/data")


def test_scientific_table_comparison_excludes_only_timing(tmp_path):
    actual, expected = tmp_path / "a.csv", tmp_path / "b.csv"
    expected.write_text("algorithm,regret,elapsed_seconds_seed_sd,seed_benefits\na,1.0,3,1;2\n")
    actual.write_text(
        "algorithm,regret,elapsed_seconds_seed_sd,seed_benefits\na,1.000000001,9,1.000000001;2\n"
    )
    assert repro.compare_tables(actual, expected)["rows"] == 1
    actual.write_text("algorithm,regret,elapsed_seconds_seed_sd,seed_benefits\na,2.0,3,1;2\n")
    with pytest.raises(ValueError, match="Scientific result differs"):
        repro.compare_tables(actual, expected)


def test_corrupt_archived_selection_input_rejected(tmp_path):
    folder = tmp_path / "artifacts/development_v3_analysis"
    folder.mkdir(parents=True)
    other = tmp_path / "artifacts/confirmation_v3_analysis"
    other.mkdir()
    (tmp_path / "evidence.txt").write_text("corrupt")
    item = {"path": "/old/root/evidence.txt", "sha256": "0" * 64, "kind": "run_summary"}
    (folder / "selection.json").write_text(json.dumps({"selection_input_files": [item]}))
    (other / "review.json").write_text(json.dumps({"source_files": []}))
    with pytest.raises(ValueError, match="hash mismatch"):
        repro.collect_archive_files(tmp_path, repro.RootMap("/old/root", tmp_path))


def test_original_frozen_analyzer_and_protocol_still_match_plan():
    plan = repro.read(ROOT / "artifacts/v3_confirmation_plan.json")
    assert repro.sha(ROOT / "scripts/analyze_v3_study.py") == plan["analysis_script_sha256"]
    assert repro.sha(ROOT / "docs/v3_analysis_protocol.md") == plan["analysis_protocol_sha256"]
    assert (
        repro.sha(ROOT / "artifacts/development_v3_analysis/selection.json")
        == plan["selection_sha256"]
    )


def test_archive_only_oracle_preparation_uses_historical_dependencies(tmp_path):
    destination = tmp_path / "oracle"
    receipt = repro.prepare_oracle(ROOT, destination)
    assert (
        repro.sha(destination / "src/neuralbandit/agents/committee.py")
        == receipt["historical_committee_sha256"]
    )
    assert (
        repro.sha(destination / "scripts/v3_environment_diagnostics.py") == receipt["script_sha256"]
    )
    with pytest.raises(FileExistsError):
        repro.prepare_oracle(ROOT, destination)


def test_fresh_plan_is_new_provenance_without_changing_scientific_contract(tmp_path):
    original = repro.read(ROOT / "artifacts/v3_confirmation_plan.json")
    before = json.dumps(original, sort_keys=True)
    selection = tmp_path / "selection.json"
    selection.write_text('{"new": "provenance"}')
    derived = repro.reproduction_plan(original, selection, "later", tmp_path / "snapshot")
    assert json.dumps(original, sort_keys=True) == before
    assert derived["selection_sha256"] == repro.sha(selection)
    assert "declared_at_utc" not in derived
    assert derived["original_declared_at_utc"] == original["declared_at_utc"]
    for field in (
        "code_hash",
        "source_files",
        "resolved_configs_hash",
        "seeds",
        "regret_pairs",
        "secondary_holm_family",
    ):
        assert derived[field] == original[field]

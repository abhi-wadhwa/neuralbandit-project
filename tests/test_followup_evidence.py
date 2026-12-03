"""Release gates reject incomplete/stale evidence and verify streamed bytes."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "export_followup_evidence", Path(__file__).parents[1] / "scripts/export_followup_evidence.py"
)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def write(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def fixture_matrix(root):
    run_id = "a" * 20
    record = dict(
        run_id=run_id, config_hash="config", method="method", environment="task", seed=1, horizon=10
    )
    plan = dict(code_hash="source", records=[record], total_rounds=10)
    summary = dict(
        record, code_hash="source", algorithm="method", status="completed", completed_rounds=10
    )
    prefix = "runs/fixture/" + run_id + "/"
    bound = {}
    for name in exporter.REQUIRED:
        path = write(root, prefix + name, summary if name == "summary.json" else {})
        bound[prefix + name] = exporter.digest(path)
    write(root, prefix + "checkpoint.pt.tmp", {"must_not_pack": True})
    write(root, prefix + "stdout.log", {"must_not_pack": True})
    write(
        root,
        "runs/fixture/sweep_manifest.json",
        dict(code_hash="source", status="completed", errors=[], expected=[record], total_rounds=10),
    )
    return plan, bound, prefix


@pytest.mark.parametrize(
    "bad", ["../secret", "/absolute", "C:/absolute", "runs\\file", "a/../b", "a//b"]
)
def test_paths_cannot_escape_or_alias(bad):
    with pytest.raises(ValueError):
        exporter.safe_relative(bad)


def test_complete_manifest_excludes_operational_files_and_roundtrips(tmp_path):
    plan, bound, _ = fixture_matrix(tmp_path)
    evidence = exporter.Evidence(tmp_path)
    exporter.complete_matrix(evidence, plan, "runs/fixture", 1, bound)
    archive = tmp_path / "evidence.zip"
    expected = exporter.write_zip(evidence, archive, evidence.files, "fixture", 1, 10)
    assert exporter.verify_zip(archive) == expected
    assert not any(name.endswith((".tmp", ".log")) for name in expected["files"])
    assert len(expected["archive_run_ids"]) == 1
    assert len(expected["files"]) == 6


def test_paused_summary_cannot_be_released(tmp_path):
    plan, bound, prefix = fixture_matrix(tmp_path)
    path = tmp_path / prefix / "summary.json"
    summary = json.loads(path.read_text())
    summary["status"] = "paused"
    path.write_text(json.dumps(summary))
    bound[prefix + "summary.json"] = exporter.digest(path)
    with pytest.raises(ValueError, match="Incomplete run"):
        exporter.complete_matrix(exporter.Evidence(tmp_path), plan, "runs/fixture", 1, bound)


def test_incomplete_sweep_is_not_a_completed_study(tmp_path):
    plan, bound, _ = fixture_matrix(tmp_path)
    write(tmp_path, "runs/fixture/sweep_manifest.json", dict(status="running"))
    with pytest.raises(ValueError, match="Incomplete sweep"):
        exporter.complete_matrix(exporter.Evidence(tmp_path), plan, "runs/fixture", 1, bound)


def test_raw_hash_mismatch_fails_before_archive(tmp_path):
    plan, bound, prefix = fixture_matrix(tmp_path)
    (tmp_path / prefix / "checkpoint.pt").write_text("changed")
    with pytest.raises(ValueError, match="Hash mismatch"):
        exporter.complete_matrix(exporter.Evidence(tmp_path), plan, "runs/fixture", 1, bound)


def test_no_unbound_checkpoint_can_be_packed(tmp_path):
    plan, bound, prefix = fixture_matrix(tmp_path)
    del bound[prefix + "checkpoint.pt"]
    with pytest.raises(ValueError, match="Unbound raw evidence"):
        exporter.complete_matrix(exporter.Evidence(tmp_path), plan, "runs/fixture", 1, bound)


def test_changed_input_after_gate_fails_streaming_check(tmp_path):
    evidence = exporter.Evidence(tmp_path)
    path = write(tmp_path, "artifacts/receipt.json", {"value": 1})
    evidence.bind("artifacts/receipt.json")
    path.write_text("changed")
    with pytest.raises(ValueError, match="Input changed during ZIP write"):
        exporter.write_zip(evidence, tmp_path / "pending.zip.part", evidence.files, "fixture", 0, 0)


def test_reference_progress_receipt_is_never_exportable(tmp_path):
    write(
        tmp_path,
        "artifacts/reference_v4_independent_validation.json",
        dict(status="incomplete_progress_only", publication_gate_passed=False),
    )
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="partial reference export is forbidden"):
        exporter.export(tmp_path, "reference", output)
    assert not output.exists()


def test_duplicate_zip_entry_rejected(tmp_path):
    path = tmp_path / "invalid.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("EVIDENCE_MANIFEST.json", json.dumps({"files": {}}))
        with pytest.warns(UserWarning):
            archive.writestr("EVIDENCE_MANIFEST.json", json.dumps({"files": {}}))
    with pytest.raises(ValueError, match="Duplicate ZIP member"):
        exporter.verify_zip(path)

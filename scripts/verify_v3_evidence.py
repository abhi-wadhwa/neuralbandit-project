"""Verify recorded local V3 evidence hashes, including the retained raw arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from analyze_v3_study import snapshot_identity

from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import code_identity

ROOT = Path(__file__).resolve().parents[1]


def main(output: Path):
    checked = {}

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def check(path, expected):
        path = path.resolve()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Hash mismatch: {path}")
        checked[str(path)] = actual

    art = ROOT / "artifacts"
    for name in ("v3_existing", "development_v3_analysis", "confirmation_v3_analysis"):
        directory = art / name
        if not directory.exists():
            raise FileNotFoundError(f"Complete required analysis first: {directory}")
        integrity = read(directory / "integrity.json")
        for relative, expected in integrity["artifacts"].items():
            check(directory / relative, expected)
        for item in integrity["source_files"]:
            check(Path(item["path"]), item["sha256"])
    for name in ("v3_environment_diagnostics", "v3_environment_diagnostics_mse"):
        directory = art / name
        manifest = read(directory / "manifest.json")
        check(directory / "plan.json", manifest["plan_hash"])
        for relative, expected in manifest["files"].items():
            check(directory / relative, expected)
    historical = read(art / "v3_environment_diagnostics_mse/provenance_clarification.json")
    check(ROOT / historical["archived_committee_path"], historical["archived_committee_sha256"])
    check(ROOT / historical["executed_script_path"], historical["executed_script_sha256"])
    check(art / "v3_environment_diagnostics/executed_script.py",
          read(art / "v3_environment_diagnostics/plan.json")["script_hash"])
    directory = art / "v3_replay_diagnostics"
    manifest = read(directory / "manifest.json")
    check(directory / "plan.json", manifest["plan_sha256"])
    check(directory / "protocol.json", manifest["protocol_sha256"])
    for relative, expected in manifest["output_hashes"].items():
        check(directory / relative, expected)
    plan = read(directory / "plan.json")
    for item in plan["logs"] + plan["evaluators"]:
        check(directory / item["path"], item["file_sha256"])
    for item in read(directory / "runs.json"):
        check(directory / item["checkpoint"], item["checkpoint_sha256"])
    directory = art / "v3_replay_analysis"
    manifest = read(directory / "manifest.json")
    check(ROOT / "scripts/analyze_v3_replay.py", manifest["analysis_script_sha256"])
    check(art / "v3_replay_diagnostics/manifest.json", manifest["input_manifest_sha256"])
    for relative, expected in manifest["outputs"].items():
        check(directory / relative, expected)
    directory = art / "v3_replay_budget"
    manifest = read(directory / "manifest.json")
    check(directory / "protocol.json", manifest["protocol_hash"])
    check(directory / "metrics.csv", manifest["metrics_hash"])
    check(directory / "epoch1_exact_equivalence.json", manifest["equivalence_hash"])
    for item in manifest["outputs"]:
        check(directory / item["path"], item["sha256"])
    directory = art / "v3_initial_step_geometry"
    manifest = read(directory / "manifest.json")
    check(ROOT / "scripts/v3_initial_step_geometry.py", manifest["script_sha256"])
    check(ROOT / "configs/development_v3.yaml", manifest["config_sha256"])
    for relative, expected in manifest["outputs"].items():
        check(directory / relative, expected)
    source_hash, mapping = snapshot_identity(art / "v3_source_snapshot")
    assert code_identity()["code_hash"] == source_hash
    for stage in ("development", "confirmation"):
        plan = read(art / f"v3_{stage}_plan.json")
        assert plan["source_files"] == mapping and plan["code_hash"] == source_hash
        config_path = ROOT / f"configs/{stage}_v3.yaml"
        check(config_path, plan["config_sha256"])
        check(ROOT / f"docs/v3_{stage}_plan.md", plan["plan_sha256"])
        assert canonical_hash(resolve_configs(config_path)) == plan["resolved_configs_hash"]
    if output.exists():
        raise FileExistsError("Choose a fresh validation receipt path")
    receipt = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "status": "all_recorded_hashes_match",
        "code_hash": source_hash,
        "unique_files_verified": len(checked),
        "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": checked,
        "scope": "Local artifact integrity, not a certification of scientific validity or novelty",
    }
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)

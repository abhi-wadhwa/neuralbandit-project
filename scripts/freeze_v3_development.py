"""Freeze development provenance and a portable copy of scientific source."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import code_identity

ROOT = Path(__file__).resolve().parents[1]
snapshot = ROOT / "artifacts/v3_source_snapshot"
plan_path = ROOT / "artifacts/v3_development_plan.json"
if snapshot.exists() or plan_path.exists():
    raise FileExistsError("refusing to overwrite frozen development provenance")
expected = "d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653"
identity = code_identity()
assert identity["code_hash"] == expected
files = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "pyproject.toml", ROOT / "uv.lock"]
hashes = {}
for source in files:
    relative = source.relative_to(ROOT)
    destination = snapshot / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    hashes[relative.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
configs = resolve_configs(ROOT / "configs/development_v3.yaml")
plan = {
    "declared_at_utc": datetime.now(UTC).isoformat(),
    "status": "frozen_development_before_online_outcomes",
    "code_hash": expected,
    "source_snapshot": "artifacts/v3_source_snapshot",
    "source_files": hashes,
    "resolved_configs_hash": canonical_hash(configs),
    "plan_sha256": hashlib.sha256((ROOT / "docs/v3_development_plan.md").read_bytes()).hexdigest(),
    "config_sha256": hashlib.sha256((ROOT / "configs/development_v3.yaml").read_bytes()).hexdigest(),
    "seeds": list(range(5000, 5010)),
    "runs": len(configs),
    "rounds": sum(c["horizon"] for c in configs),
    "primary_environment": "synthetic_irregular",
    "baseline": "v2_marginal",
    "selection": "lowest_equal_environment_seed_mean_final_regret_rate_then_lexicographic",
    "eligibility": "strictly_lower_development_score_than_baseline",
    "confirmation_seeds_reserved": list(range(6000, 6020)),
    "future_main_seeds_reserved": list(range(4000, 4010)),
    "confirmation_stop_after_one_cohort": True,
}
plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: plan[k] for k in ["code_hash", "runs", "rounds", "resolved_configs_hash"]}))

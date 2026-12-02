"""Freeze the one allowed V3 confirmation from completed development selection."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import yaml
from analyze_v3_study import final_methods, final_pairs, scientific_config_hash

from neuralbandit.analysis.aggregate import sha256
from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import code_identity

ROOT = Path(__file__).resolve().parents[1]


def freeze(selection_path: Path):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not selection["eligible"] or not selection["selected_candidate"]:
        raise ValueError("No eligible development candidate: stop this iteration")
    if code_identity()["code_hash"] != selection["code_hash"]:
        raise ValueError("Scientific source changed after development")
    analyzer = ROOT / "scripts/analyze_v3_study.py"
    protocol = ROOT / "docs/v3_analysis_protocol.md"
    if sha256(analyzer) != selection["analysis_script_sha256"]:
        raise ValueError("Analyzer changed after selection")
    if sha256(protocol) != selection["analysis_protocol_sha256"]:
        raise ValueError("Analysis protocol changed after selection")
    for relative, expected in selection["analysis_helper_hashes"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError("Analysis helper changed after selection")
    for item in selection["selection_input_files"]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Development evidence changed after selection")
    for summary in (ROOT / "runs").rglob("summary.json"):
        prior = json.loads(summary.read_text(encoding="utf-8"))
        if 6000 <= prior.get("seed", -1) < 6020:
            raise ValueError(f"Confirmation seed already exposed in this project: {summary}")
    dev_plan = json.loads((ROOT / "artifacts/v3_development_plan.json").read_text())
    config = yaml.safe_load((ROOT / "configs/development_v3.yaml").read_text())
    if canonical_hash(resolve_configs(ROOT / "configs/development_v3.yaml")) != selection[
        "resolved_configs_hash"
    ]:
        raise ValueError("Development configuration changed")
    candidate, baseline = selection["selected_candidate"], selection["baseline"]
    methods = final_methods(candidate, baseline)
    pairs = final_pairs(candidate, baseline)
    config = deepcopy(config)
    config.update(experiment="v3_learning_locked_confirmation", seeds=list(range(6000, 6020)))
    variants = {variant["label"]: variant for variant in config["variants"]}
    config["variants"] = [variants[label] for label in methods]
    paths = {
        "config": ROOT / "configs/confirmation_v3.yaml",
        "document": ROOT / "docs/v3_confirmation_plan.md",
        "record": ROOT / "artifacts/v3_confirmation_plan.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Refusing to overwrite a frozen confirmation")
    paths["config"].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n")
    resolved = resolve_configs(paths["config"])
    for item in resolved:
        label = item["agent"]["label"]
        if canonical_hash(item["agent"]) != selection["agent_config_hashes"][label]:
            raise ValueError("Confirmation intervention differs from selected development cell")
        environment = item["environment"]["label"]
        if scientific_config_hash(item) != selection["scientific_config_hashes"][environment]:
            raise ValueError("Confirmation environment/horizon/logging differs from development")
    secondary = 2 * len(pairs) - 1
    text = f"""# Locked version-3 confirmation

Frozen after the full 200-run development matrix, before accessing any 6000-range run. The predeclared rule selected **{candidate}** with mean regret rate {selection['candidate_score']:.9f}, compared with {baseline} at {selection['baseline_score']:.9f}. These scores are exploratory selection evidence.

Evaluate exactly {len(resolved)} runs / {sum(c['horizon'] for c in resolved):,} rounds: seeds 6000–6019, stationary and irregular environments, 20,000 rounds, methods {', '.join(methods)}. All scientific settings, rewards, architectures, and hyperparameters remain those of the development cells. No tuning, extra seeds, or optional stopping. Seeds 4000–4009 remain reserved.

Primary: {baseline}-minus-{candidate} final cumulative expected pseudo-regret on synthetic_irregular. Positive means the selected method improves. Use the frozen analyzer's 10,000 paired whole-seed bootstrap resamples, 95% percentile interval, and two-sided exact sign test (zero differences excluded). Support requires mean >0, interval entirely >0, and sign p<.05. The bootstrap concerns a mean; the sign test concerns the probability of improvement, so they are distinct checks.

Secondary family: final regret for the following directed control-minus-method pairs in each environment, excluding the one primary comparison: {pairs}. There are **{secondary}** Holm-adjusted sign tests. Intervals are unadjusted marginal intervals, not simultaneous confidence intervals. Realized reward, learning curves, runtime, scoring error, saturation, and update norms are descriptive secondary metrics; no favorable diagnostic becomes a replacement primary endpoint.

The opposite-weighting cell controls loss/bias; normalized_mse controls the 1/K step-scale change. Identical method labels are deduplicated. The v2 anchor is marginal weighting with selected-model feedback, not original conditional-weighted NB2. Results must retain LinUCB even if it wins. Do not pool development and final cohorts. Stop after this cohort regardless of outcome. This is a short synthetic follow-up, not a theorem, real-data result, or complete source-paper reproduction.

The JSON freeze records exact source, resolved configuration, development selection, analyzer/helper, and analysis-protocol hashes. See [development plan](v3_development_plan.md) and [analysis protocol](v3_analysis_protocol.md).
"""
    paths["document"].write_text(text, encoding="utf-8", newline="\n")
    plan = {
        "declared_at_utc": datetime.now(UTC).isoformat(),
        "status": "frozen_final_confirmation_before_outcomes",
        "code_hash": selection["code_hash"],
        "source_files": dev_plan["source_files"],
        "source_snapshot": dev_plan["source_snapshot"],
        "resolved_configs_hash": canonical_hash(resolved),
        "config_sha256": sha256(paths["config"]),
        "plan_sha256": sha256(paths["document"]),
        "analysis_script_sha256": sha256(analyzer),
        "analysis_helper_hashes": selection["analysis_helper_hashes"],
        "analysis_protocol_sha256": sha256(protocol),
        "selection_sha256": sha256(selection_path),
        "selection_path": str(selection_path.resolve()),
        "seeds": list(range(6000, 6020)),
        "runs": len(resolved),
        "rounds": sum(c["horizon"] for c in resolved),
        "primary_method": candidate,
        "primary_environment": "synthetic_irregular",
        "baseline": baseline,
        "regret_pairs": pairs,
        "secondary_holm_family": secondary,
        "stop_after_this_cohort_regardless_of_result": True,
    }
    paths["record"].write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: plan[k] for k in ("primary_method", "runs", "rounds", "secondary_holm_family")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    freeze(parser.parse_args().selection)

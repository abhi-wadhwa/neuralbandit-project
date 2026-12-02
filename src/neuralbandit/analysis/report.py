"""Fail-closed research reporting with source and artifact checksums."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .adaptation import aggregate_adaptation
from .aggregate import (
    ReportValidationError,
    discover_runs,
    environment_label,
    experiment_label,
    group_key,
    sha256,
)
from .plots import make_plots
from .statistics import describe, paired_bootstrap


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


ORIGINAL_LABELS = {"nb2_original", "original_nb2", "original", "neuralbandit2_original"}


def _original(rec) -> bool:
    s = rec.summary
    if s["algorithm"] in ORIGINAL_LABELS:
        return True
    cfg = s.get("config", {}).get("agent", {})
    selector = cfg.get("selector", {})
    return cfg.get("name") == "neuralbandit2" and selector.get("kind") == "exp3"


def _diagnostic_sources(records) -> list[dict]:
    sources = []
    for rec in records:
        path = rec.path / "diagnostics.npz"
        if not path.exists():
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                for name in data.files:
                    a = data[name]
                    if a.dtype.kind in "fci" and not np.isfinite(a).all():
                        raise ValueError(f"Nonfinite diagnostic array {name}")
                if "model_probabilities" in data and data["model_probabilities"].size:
                    p = data["model_probabilities"]
                    if (
                        p.ndim != 2
                        or np.any(p < 0)
                        or np.any(p > 1)
                        or not np.allclose(p.sum(axis=1), 1, atol=1e-7)
                    ):
                        raise ValueError("Invalid diagnostic model probabilities")
                for field in ("model_probabilities", "greedy_expected_rewards"):
                    if (
                        field in data
                        and "rounds" in data
                        and len(data[field]) != len(data["rounds"])
                    ):
                        raise ValueError(f"Diagnostic {field} length disagrees with rounds")
            sources.append({"path": str(path), "sha256": sha256(path), "kind": "run_diagnostics"})
        except (ValueError, TypeError, OSError) as exc:
            raise ReportValidationError([f"{path}: {exc}"]) from exc
    return sources


def generate_report(input_dirs: list[Path], output: Path, allow_incomplete: bool = False) -> dict:
    records, warnings, provenance = discover_runs(input_dirs, allow_incomplete)
    provenance.extend(_diagnostic_sources(records))
    events, adaptation = aggregate_adaptation(records)
    output = Path(output).resolve()
    if (output / "report.json").exists():
        raise FileExistsError(f"Report already exists; choose a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for rec in records:
        groups[group_key(rec.summary)].append(rec)

    aggregates, comparisons, per_seed = [], [], []
    for key, group in sorted(groups.items()):
        methods = defaultdict(list)
        for rec in group:
            s = rec.summary
            methods[s["algorithm"]].append(rec)
            per_seed.append(
                {
                    k: s[k]
                    for k in (
                        "run_id",
                        "seed",
                        "algorithm",
                        "track",
                        "horizon",
                        "cumulative_reward",
                        "cumulative_regret",
                        "regret_kind",
                        "elapsed_seconds",
                        "rounds_per_second",
                        "config_hash",
                        "code_hash",
                        "data_hash",
                    )
                }
                | {"experiment": experiment_label(s), "environment": environment_label(s)}
            )
        for method, reps in sorted(methods.items()):
            aggregate = {
                "experiment": key[0],
                "track": key[1],
                "environment": key[2],
                "algorithm": method,
                "horizon": reps[0].summary["horizon"],
                "n_seeds": len(reps),
                "regret_kind": reps[0].summary["regret_kind"],
            }
            for field in (
                "cumulative_reward",
                "cumulative_regret",
                "elapsed_seconds",
                "rounds_per_second",
            ):
                stats = describe([r.summary[field] for r in reps])
                aggregate[field + "_mean"] = stats["mean"]
                aggregate[field + "_std"] = stats["std"]
            aggregates.append(aggregate)
        originals = set(methods) & ORIGINAL_LABELS
        if not originals:
            originals = {r.summary["algorithm"] for r in group if _original(r)}
        if len(originals) > 1:
            raise ReportValidationError(
                [f"Multiple original NB2 labels in {key}: {sorted(originals)}"]
            )
        if not originals:
            warnings.append(
                f"No original NB2 comparator in {key}; no original-versus-method paired analysis"
            )
            continue
        original = next(iter(originals))
        base = {r.summary["seed"]: r.summary["cumulative_reward"] for r in methods[original]}
        for method, reps in sorted(methods.items()):
            if method == original:
                continue
            candidate = {r.summary["seed"]: r.summary["cumulative_reward"] for r in reps}
            if not set(base) & set(candidate):
                warnings.append(f"No paired seeds for {method} vs {original} in {key}")
                continue
            stats = paired_bootstrap(base, candidate, require_identical_seeds=not allow_incomplete)
            primary = (
                key[:2] == ("evaluation", "extension")
                and method == "nb2_discounted"
                and all(
                    r.summary.get("config", {}).get("environment", {}).get("family") == "irregular"
                    and r.summary.get("config", {}).get("selection_applied", False)
                    for r in reps
                )
            )
            comparisons.append(
                {
                    "experiment": key[0],
                    "track": key[1],
                    "environment": key[2],
                    "baseline": original,
                    "candidate": method,
                    "metric": "cumulative_reward",
                    "direction": "positive favors candidate",
                    "primary_candidate": primary,
                    **stats,
                }
            )

    pilot = any(a["n_seeds"] < 10 or a["horizon"] < 100000 for a in aggregates)
    if pilot:
        warnings.append(
            "Contains smoke/pilot-scale evidence (<10 seeds or <100,000 rounds); this is not a completed research evaluation"
        )
    exploratory_design = any(
        r.summary["track"] not in ("extension", "reference")
        or r.summary.get("config", {}).get("reference_partial", False)
        for r in records
    )
    if exploratory_design:
        warnings.append(
            "Contains smoke, pilot, tuning, or partial-reference designs; these remain exploratory regardless of run length or seed count"
        )
    warnings.append(
        "Source-paper fidelity is interpretive: neural bias/loss conventions, NB3 reward credit, reference horizon, and practical baseline exploration settings are disclosed implementation choices, not a certified exact reproduction"
    )
    if any(not (r.path / "diagnostics.npz").exists() for r in records):
        warnings.append(
            "Some runs lack diagnostic arrays; selector/network mechanism claims cannot be inferred for those runs"
        )
    if not events:
        warnings.append(
            "No change-event summaries supplied; post-change regret and censored recovery are not reported"
        )
    if any(len(c["seeds"]) == 1 for c in comparisons):
        warnings.append("Single-seed paired differences have no uncertainty interval")

    per_fields = [
        "run_id",
        "experiment",
        "track",
        "environment",
        "algorithm",
        "seed",
        "horizon",
        "cumulative_reward",
        "cumulative_regret",
        "regret_kind",
        "elapsed_seconds",
        "rounds_per_second",
        "config_hash",
        "code_hash",
        "data_hash",
    ]
    _write_csv(output / "per_seed.csv", per_seed, per_fields)
    _write_csv(output / "aggregates.csv", aggregates, list(aggregates[0]))
    comp_fields = [
        "experiment",
        "track",
        "environment",
        "baseline",
        "candidate",
        "metric",
        "n_pairs",
        "mean_difference",
        "ci_low",
        "ci_high",
        "direction",
        "primary_candidate",
    ]
    flat_comparisons = []
    for c in comparisons:
        interval = c["confidence_interval"] or (None, None)
        flat_comparisons.append({**c, "ci_low": interval[0], "ci_high": interval[1]})
    _write_csv(output / "comparisons.csv", flat_comparisons, comp_fields)
    if events:
        event_fields = [
            "run_id",
            "experiment",
            "track",
            "environment",
            "algorithm",
            "seed",
            "round",
            "post_change_regret",
            "post_change_window_rounds",
            "recovery_round",
            "recovery_censored",
            "recovery_applicable",
            "recovery_threshold",
        ]
        _write_csv(output / "change_events.csv", events, event_fields)
        _write_csv(output / "adaptation_per_seed.csv", adaptation, list(adaptation[0]))
    plots = make_plots(records, output / "figures")

    report = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "output": str(output),
        "n_completed_runs": len(records),
        "complete_declared_matrix": not any(
            "missing" in w.lower()
            or "manifest" in w.lower()
            or "unmatched" in w.lower()
            or "noncompleted" in w.lower()
            for w in warnings
        ),
        "allow_incomplete": allow_incomplete,
        "evidence_level": "pilot_or_partial"
        if pilot or exploratory_design or allow_incomplete
        else "evaluation_artifacts",
        "not_a_submission_readiness_certificate": True,
        "warnings": sorted(set(warnings)),
        "groups": aggregates,
        "paired_comparisons": comparisons,
        "adaptation_per_seed": adaptation,
        "source_files": provenance,
        "figures": ["figures/" + name for name in plots],
        "statistical_unit": "whole run (paired seed), never individual rounds",
        "curve_shading": "plus/minus one sample standard deviation across seeds",
    }
    _write_json(output / "report.json", report)
    lines = [
        "# Experiment results",
        "",
        f"Validated completed runs: **{len(records)}**.",
        "",
        "This report describes recorded experiments. It does not certify full source-paper reproduction, novelty, or submission readiness.",
        "",
        "## Evidence limits",
        "",
    ]
    lines.extend("- " + w for w in report["warnings"])
    if not report["warnings"]:
        lines.append(
            "- No input-completeness warnings; scientific limitations still require review."
        )
    lines.extend(
        [
            "",
            "## Per-method summaries",
            "",
            "| Track / environment | Method | Seeds | Rounds | Reward mean | Regret mean | Regret definition |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for a in aggregates:
        lines.append(
            f"| {a['experiment']} / {a['track']} / {a['environment']} | {a['algorithm']} | {a['n_seeds']} | {a['horizon']} | {a['cumulative_reward_mean']:.3f} | {a['cumulative_regret_mean']:.3f} | {a['regret_kind']} |"
        )
    lines.extend(
        [
            "",
            "## Paired reward differences",
            "",
            "Differences are candidate minus original NB2, resampling paired whole seeds with 10,000 bootstrap draws. Positive values favor the candidate. Secondary comparisons are exploratory; no multiplicity-adjusted discovery claim is made.",
            "",
            "| Environment | Candidate | Pairs | Mean difference | 95% paired bootstrap interval |",
            "|---|---|---:|---:|---|",
        ]
    )
    for c in comparisons:
        ci = c["confidence_interval"]
        interval = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "Not estimable from one pair"
        lines.append(
            f"| {c['experiment']} / {c['track']} / {c['environment']} | {c['candidate']} | {c['n_pairs']} | {c['mean_difference']:.3f} | {interval} |"
        )
    if adaptation:
        lines.extend(
            [
                "",
                "## Adaptation diagnostics",
                "",
                "`adaptation_per_seed.csv` aggregates change events within each run. Event windows stop at the next change or run end. Recovery fractions exclude inapplicable regimes; mean recovery times condition on observed recovery and must not be interpreted as uncensored overall means. No individual change event is treated as an independent replicate.",
                "",
            ]
        )
    lines.extend(
        [
            "",
            "## Figures",
            "",
            "Curve bands are ±1 sample SD across seeds, not confidence intervals. Diagnostic figures use the smallest seed for each method, not the best-performing seed.",
            "",
        ]
    )
    for plot in report["figures"]:
        lines.append(f"![{Path(plot).stem}]({plot})\n")
    lines.extend(
        [
            "## Reproduce and inspect",
            "",
            "The CSV files retain per-seed values. `report.json` contains comparison details, exact paired seeds, and source-file hashes. `integrity.json` hashes every generated artifact. Check the run configs, deviations, data manifests, tuning selection, and completeness of the intended experiment matrix before making a research claim.",
            "",
        ]
    )
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")
    artifacts = {
        str(p.relative_to(output)).replace("\\", "/"): sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "integrity.json"
    }
    _write_json(
        output / "integrity.json",
        {"schema_version": 1, "artifacts": artifacts, "source_files": provenance},
    )
    check = verify_report(output)
    if not check["valid"]:
        raise ReportValidationError(check["errors"])
    return report


def verify_report(output: Path) -> dict:
    output = Path(output).resolve()
    errors = []
    try:
        integrity = json.loads((output / "integrity.json").read_text(encoding="utf-8"))
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        if integrity.get("schema_version") != 1 or report.get("schema_version") != 1:
            errors.append("Unsupported report/integrity schema")
        artifacts = integrity.get("artifacts", {})
        for required in (
            "report.json",
            "results.md",
            "per_seed.csv",
            "aggregates.csv",
            "comparisons.csv",
        ):
            if required not in artifacts:
                errors.append(f"Required artifact absent from manifest: {required}")
        for name, expected in artifacts.items():
            file = (output / name).resolve()
            if not file.is_relative_to(output):
                errors.append(f"Artifact escapes report directory: {name}")
            elif not file.is_file():
                errors.append(f"Artifact missing: {name}")
            elif sha256(file) != expected:
                errors.append(f"Artifact checksum mismatch: {name}")
        for source in integrity.get("source_files", []):
            file = Path(source["path"])
            if not file.is_file():
                errors.append(f"Source missing: {file}")
            elif sha256(file) != source["sha256"]:
                errors.append(f"Source checksum mismatch: {file}")
        if not report.get("n_completed_runs", 0):
            errors.append("Report contains no completed runs")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Cannot verify report: {exc}")
    return {"valid": not errors, "errors": errors, "output": str(output)}

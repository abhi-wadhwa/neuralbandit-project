"""Freeze, run and analyze the direct-comparison extension without changing V3."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from analyze_methodology_study import curve_metrics, exact_sign_p, holm_adjust, validate_rich

from neuralbandit.analysis.aggregate import discover_runs, sha256
from neuralbandit.analysis.statistics import paired_bootstrap
from neuralbandit.checkpoint import load_checkpoint
from neuralbandit.config import canonical_hash, resolve_configs
from neuralbandit.runner import code_identity, execute_sweep, run_identity

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "artifacts/extension_v4_plan.json"
CONFIGS = [ROOT / "configs/extension_v4_synthetic.yaml", ROOT / "configs/extension_v4_covtype.yaml"]
METHODS = ["nb2_original", "v2_marginal", "normalized_mse", "unweighted_mse", "linucb"]
PRIMARY = ("synthetic_irregular_default", "nb2_original")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolved():
    return [c for path in CONFIGS for c in resolve_configs(path)]


def freeze():
    if PLAN.exists() or any(p.exists() for p in CONFIGS):
        raise FileExistsError("Refusing to replace the fixed V4 protocol")
    cfg = yaml.safe_load((ROOT / "configs/confirmation_v3.yaml").read_text())
    cfg.update(
        experiment="extension_v4_direct_comparison",
        track="extension",
        seeds=list(range(8100, 8120)),
    )
    cfg["logging"] = dict(
        interval=500, checkpoint_interval=10000, diagnostics=True, full_round_trace=False
    )
    variants = {v["label"]: v for v in cfg["variants"]}
    variants["nb2_original"] = dict(
        label="nb2_original",
        overrides=dict(agent=dict(importance_weighting="conditional_behavior")),
    )
    cfg["variants"] = [variants[name] for name in METHODS]
    cfg["environments"] = [
        dict(label=f"synthetic_{family}_{level}", family=family, nonlinear_scale=scale)
        for family in ["stationary", "irregular"]
        for level, scale in [("default", 1.0), ("high", 4.0)]
    ]
    CONFIGS[0].write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    real = deepcopy(cfg)
    real.update(seeds=list(range(8200, 8220)), horizon=50000)
    real["environment"] = dict(
        name="covtype",
        family="stationary",
        data_dir="data/covtype",
        calibration_fraction=0.1,
        preprocessing_seed=42,
        drift_interval=10000,
    )
    real["environments"] = [
        dict(label=f"covtype_{family}_extension", family=family)
        for family in ["stationary", "abrupt"]
    ]
    CONFIGS[1].write_text(yaml.safe_dump(real, sort_keys=False), encoding="utf-8")
    configs = resolved()
    identity = code_identity()
    prior_seeds = set()
    for summary in (ROOT / "runs").rglob("summary.json"):
        prior_seeds.add(json.loads(summary.read_text())["seed"])
    used = {c["seeds"][0] for c in configs}
    if used & prior_seeds:
        raise ValueError(f"Declared seeds already exposed: {sorted(used & prior_seeds)}")
    records = [
        dict(
            run_id=run_identity(c, identity["code_hash"]),
            config_hash=canonical_hash(c),
            seed=c["seeds"][0],
            method=c["agent"]["label"],
            environment=c["environment"]["label"],
            horizon=c["horizon"],
        )
        for c in configs
    ]
    assert len(records) == 600 and len({r["run_id"] for r in records}) == 600
    dump(
        PLAN,
        dict(
            schema_version=1,
            status="fixed_before_outcomes",
            declared_at_utc=datetime.now(UTC).isoformat(),
            code_hash=identity["code_hash"],
            configs={p.relative_to(ROOT).as_posix(): sha256(p) for p in CONFIGS},
            analysis_script_sha256=sha256(Path(__file__)),
            analysis_helper_sha256=sha256(Path(__file__).with_name("analyze_methodology_study.py")),
            n_runs=600,
            total_rounds=sum(r["horizon"] for r in records),
            records=records,
            primary=dict(
                environment=PRIMARY[0],
                control=PRIMARY[1],
                candidate="unweighted_mse",
                metric="cumulative_pseudo_regret",
            ),
            comparison_contract="UNW versus four controls within each of six tasks; positive control-minus-UNW favors UNW; no cross-task pooling",
            inference=dict(
                n_pairs=20,
                bootstrap_samples=10000,
                bootstrap_seed=1729,
                confidence=0.95,
                primary_sign_test="two-sided, exact, exclude ties",
                secondary_family_size=23,
                secondary_adjustment="Holm on sign-test p values",
                intervals="unadjusted percentile paired whole-seed bootstrap",
            ),
            primary_support_rule="mean benefit > 0, paired interval lower > 0, exact sign p < .05",
            no_tuning=True,
            setting_choice="Architecture/exploration/rates inherited unchanged from V3; scale4 and 50k CoverType fixed before these outcomes",
            source_settings_warning="Matched original conditional-NB2 mechanism uses rates .001/.01/.1 and epsilon .05, not source-reference rates .01/.1/1 and epsilon .005",
            metric_warning="CoverType perfect-label regret is classification mistakes, not the source's offline-classifier comparator",
            scope="Fresh direct comparison and short real-data extension; separate from historical reference reproduction",
        ),
    )
    print(json.dumps(dict(plan=str(PLAN), n_runs=600, rounds=sum(r["horizon"] for r in records))))


def verify_plan():
    plan = json.loads(PLAN.read_text())
    if code_identity()["code_hash"] != plan["code_hash"]:
        raise ValueError("Scientific source changed after protocol freeze")
    if sha256(Path(__file__)) != plan["analysis_script_sha256"]:
        raise ValueError("V4 analyzer changed after protocol freeze")
    if (
        sha256(Path(__file__).with_name("analyze_methodology_study.py"))
        != plan["analysis_helper_sha256"]
    ):
        raise ValueError("Analysis helper changed after protocol freeze")
    if any(sha256(ROOT / name) != digest for name, digest in plan["configs"].items()):
        raise ValueError("Configuration changed after protocol freeze")
    configs = resolved()
    actual = {(run_identity(c, plan["code_hash"]), canonical_hash(c)) for c in configs}
    expected = {(r["run_id"], r["config_hash"]) for r in plan["records"]}
    if actual != expected:
        raise ValueError("Resolved matrix differs from fixed protocol")
    return plan, configs


def analyze(input_root, output):
    if output.exists():
        raise FileExistsError("Analysis output must be new")
    plan, _ = verify_plan()
    records, warnings, _ = discover_runs([input_root])
    if warnings:
        raise ValueError(f"Unexpected incomplete evidence: {warnings}")
    expected = {r["run_id"]: r for r in plan["records"]}
    if {r.summary["run_id"] for r in records} != set(expected) or len(records) != len(expected):
        raise ValueError("Incomplete, duplicate or extra runs")
    per_seed, provenance, curves = [], [], defaultdict(list)
    world_hashes = defaultdict(set)
    for rec in records:
        s = rec.summary
        target = expected[s["run_id"]]
        if s["code_hash"] != plan["code_hash"] or s["config_hash"] != target["config_hash"]:
            raise ValueError("Run source/config identity mismatch")
        if s["status"] != "completed" or s["completed_rounds"] != target["horizon"]:
            raise ValueError("Incomplete run")
        cp = load_checkpoint(rec.path / "checkpoint.pt")
        if cp["completed_rounds"] != s["horizon"] or any(
            cp[k] != s[k] for k in ["code_hash", "config_hash", "data_hash"]
        ):
            raise ValueError("Checkpoint identity mismatch")
        rewards, regrets = np.asarray(cp["rewards"]), np.asarray(cp["regrets"])
        if len(rewards) != s["horizon"] or len(regrets) != len(rewards):
            raise ValueError("Wrong trajectory length")
        if (
            not np.isfinite(rewards).all()
            or not np.isfinite(regrets).all()
            or np.any((rewards < 0) | (rewards > 1))
            or np.any((regrets < 0) | (regrets > 1))
        ):
            raise ValueError("Invalid trajectory values")
        if not np.isclose(
            rewards.sum(), s["cumulative_reward"], atol=1e-6, rtol=0
        ) or not np.isclose(regrets.sum(), s["cumulative_regret"], atol=1e-6, rtol=0):
            raise ValueError("Summary/trajectory disagreement")
        world_hashes[s["environment"], s["seed"]].add(s["data_hash"])
        row = dict(
            environment=s["environment"],
            method=s["algorithm"],
            seed=s["seed"],
            run_id=s["run_id"],
            horizon=s["horizon"],
            metric_kind=s["regret_kind"],
            **curve_metrics(rewards, regrets),
            elapsed_seconds=s["elapsed_seconds"],
            peak_rss_bytes=s["peak_rss_bytes"],
        )
        if s["algorithm"] != "linucb":
            with np.load(rec.path / "diagnostics.npz", allow_pickle=False) as archive:
                diagnostic = dict(archive)
            validate_rich(diagnostic)
            q = diagnostic["model_probabilities"]
            row["prediction_mse"] = float((q * diagnostic["model_brier_excess"]).sum(1).mean())
            row["extreme_output_saturation"] = float(
                (q * diagnostic["model_saturation_fraction"]).sum(1).mean()
            )
            for name in [
                "exploration_cost",
                "policy_expected_regret",
                "bank_approximation_gap",
                "selector_opportunity_gap",
            ]:
                row[name] = float(diagnostic[name].mean())
            row["mean_parameter_step"] = float(
                np.mean(s["network_step_diagnostics"]["mean_l2_per_model"])
            )
            row["max_parameter_step"] = float(
                np.max(s["network_step_diagnostics"]["max_l2_per_model"])
            )
        per_seed.append(row)
        indices = np.unique(np.r_[0, np.arange(499, len(regrets), 500), len(regrets) - 1])
        curves[s["environment"], s["algorithm"]].append((indices + 1, np.cumsum(regrets)[indices]))
        for name in [
            "summary.json",
            "checkpoint.pt",
            "manifest.json",
            "config.resolved.yaml",
            "metrics.csv",
            "diagnostics.npz",
        ]:
            file = rec.path / name
            if file.exists():
                provenance.append(
                    dict(
                        path=file.relative_to(ROOT).as_posix()
                        if file.is_relative_to(ROOT)
                        else str(file),
                        sha256=sha256(file),
                    )
                )
    if any(len(hashes) != 1 for hashes in world_hashes.values()):
        raise ValueError("Algorithms did not share paired potential-outcome worlds")
    by_group = defaultdict(list)
    for row in per_seed:
        by_group[row["environment"], row["method"]].append(row)
    means, comparisons = [], []
    for (env, method), rows in sorted(by_group.items()):
        row = dict(
            environment=env,
            method=method,
            n=len(rows),
            horizon=rows[0]["horizon"],
            metric_kind=rows[0]["metric_kind"],
        )
        for field in [
            "regret",
            "reward",
            "regret_rate",
            "reward_rate",
            "elapsed_seconds",
            "peak_rss_bytes",
            "last_quarter_regret_rate",
            "first_quarter_regret_rate",
            "prediction_mse",
            "extreme_output_saturation",
            "exploration_cost",
            "policy_expected_regret",
            "mean_parameter_step",
            "max_parameter_step",
        ]:
            if field in rows[0]:
                vals = np.array([r[field] for r in rows])
                row[field + "_mean"] = float(vals.mean())
                row[field + "_sd"] = float(vals.std(ddof=1))
        means.append(row)
    for env in sorted({r["environment"] for r in per_seed}):
        candidate = {r["seed"]: r["regret"] for r in by_group[env, "unweighted_mse"]}
        for control in [m for m in METHODS if m != "unweighted_mse"]:
            baseline = {r["seed"]: r["regret"] for r in by_group[env, control]}
            boot = paired_bootstrap(candidate, baseline)
            differences = np.asarray(boot["differences"])
            comparisons.append(
                dict(
                    environment=env,
                    control=control,
                    candidate="unweighted_mse",
                    primary=(env, control) == PRIMARY,
                    n_pairs=len(differences),
                    mean_benefit=boot["mean_difference"],
                    percent_benefit=100
                    * boot["mean_difference"]
                    / np.mean(list(baseline.values())),
                    ci_low=boot["confidence_interval"][0],
                    ci_high=boot["confidence_interval"][1],
                    wins=int((differences > 0).sum()),
                    ties=int((differences == 0).sum()),
                    losses=int((differences < 0).sum()),
                    exact_sign_p=exact_sign_p(differences),
                )
            )
    secondary = [r for r in comparisons if not r["primary"]]
    assert len(comparisons) == 24 and len(secondary) == 23
    for row, adjusted in zip(
        secondary, holm_adjust([r["exact_sign_p"] for r in secondary]), strict=True
    ):
        row["holm_secondary_p"] = adjusted
    primary = next(r for r in comparisons if r["primary"])
    primary_supported = (
        primary["mean_benefit"] > 0 and primary["ci_low"] > 0 and primary["exact_sign_p"] < 0.05
    )
    output.mkdir(parents=True)
    csv_write(
        output / "per_seed.csv",
        sorted(per_seed, key=lambda r: (r["environment"], r["method"], r["seed"])),
    )
    csv_write(output / "method_means.csv", means)
    csv_write(output / "paired_comparisons.csv", comparisons)
    curve_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, env in zip(axes.flat, sorted({k[0] for k in curves}), strict=True):
        for method in METHODS:
            trajectory = curves[env, method]
            x = trajectory[0][0]
            y = np.array([v[1] for v in trajectory])
            ax.plot(x, y.mean(0), label=method)
            ax.fill_between(
                x, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), alpha=0.08
            )
            curve_rows.extend(
                dict(environment=env, method=method, round=int(t), mean=float(m), sd=float(s))
                for t, m, s in zip(x, y.mean(0), y.std(0, ddof=1), strict=True)
            )
        ax.set(title=env, xlabel="Round", ylabel="Cumulative regret / mistakes")
    axes.flat[0].legend(fontsize=7)
    fig.savefig(output / "curves.pdf")
    fig.savefig(output / "curves.png", dpi=160)
    plt.close(fig)
    csv_write(output / "curve_data.csv", curve_rows)
    report = dict(
        n_runs=len(per_seed),
        total_rounds=sum(r["horizon"] for r in per_seed),
        primary=primary,
        primary_supported=bool(primary_supported),
        code_hash=plan["code_hash"],
        plan_sha256=sha256(PLAN),
        inputs=provenance,
        comparisons=comparisons,
        warnings=[
            "Matched conditional-NB2 mechanism, not historical reference hyperparameters",
            "CoverType extension has 50k rounds, not source-reference2.5M",
            "Secondary intervals are unadjusted; Holm applies to sign tests only",
            "Timing includes diagnostics and shared CPU contention",
            "Snapshot diagnostics are descriptive, not independent replicates",
            "No modern neural confidence/posterior baseline is implemented",
        ],
    )
    dump(output / "analysis.json", report)
    lines = [
        "# V4 direct comparison and broader evaluation",
        "",
        f"Completed {len(per_seed)} fixed runs / {report['total_rounds']:,} rounds. No V4 outcome selected settings or altered the protocol.",
        "",
        f"Primary original-minus-UNW irregular/default benefit: {primary['mean_benefit']:.3f} ({primary['percent_benefit']:.2f}%), 95% paired interval [{primary['ci_low']:.3f}, {primary['ci_high']:.3f}], {primary['wins']}/{primary['n_pairs']} wins; sign p={primary['exact_sign_p']:.5g}; support rule={primary_supported}.",
        "",
        "| Task | Control | UNW benefit | Relative benefit | 95% interval | Wins | Sign p / secondary Holm p |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for r in comparisons:
        lines.append(
            f"| {r['environment']} | {r['control']} | {r['mean_benefit']:.2f} | {r['percent_benefit']:.2f}% | [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['wins']}/20 | {r.get('holm_secondary_p', r['exact_sign_p']):.4g} |"
        )
    lines += [
        "",
        "Positive favors UNW; negative favors the control. These outcomes compare one matched fixed setting, not each algorithm's optimally tuned performance. Preserve all negative results.",
        "",
        "## Limitations",
        "",
    ] + ["- " + w for w in report["warnings"]]
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(
        output / "integrity.json",
        {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
    )
    print(
        json.dumps(
            dict(
                n_runs=len(per_seed),
                primary=primary,
                supported=bool(primary_supported),
                output=str(output),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "run", "analyze"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--input", type=Path, default=ROOT / "runs/extension_v4")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/extension_v4_analysis")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        plan, configs = verify_plan()
        execute_sweep(configs, args.input, args.jobs, True, None)
    else:
        analyze(args.input, args.output)

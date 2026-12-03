"""Declared finite-grid committee efficiency study; no scientific source changes."""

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
ANCHOR = "full15_unweighted"
BANKS = {
    ANCHOR: ([1, 5, 25, 50, 100], [0.001, 0.010000000000000002, 0.1]),
    "three_widths": ([5, 25, 100], [0.01]),
    "three_rates": ([25], [0.001, 0.01, 0.1]),
    "single25": ([25], [0.01]),
}
CANDIDATES = sorted(set(BANKS) - {ANCHOR})
ENVS = [
    dict(label=f"synthetic_{family}_{level}", family=family, nonlinear_scale=scale)
    for family in ["stationary", "irregular"]
    for level, scale in [("default", 1.0), ("high", 4.0)]
]
ENV_NAMES = sorted(x["label"] for x in ENVS)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def locations(phase):
    stem = f"optimization_v5_{phase}"
    return ROOT / f"configs/{stem}.yaml", ROOT / f"artifacts/{stem}_plan.json"


def parameter_count(label):
    widths, rates = BANKS[ANCHOR if label == "nb2_original_matched" else label]
    return 7 * (20 + 1) * sum(widths) * len(rates)


def select(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"], row["environment"]].append(row["regret_rate"])
    if set(grouped) != {(method, env) for method in BANKS for env in ENV_NAMES}:
        raise ValueError("Development grid incomplete")
    scores = {
        method: float(np.mean([np.mean(grouped[method, env]) for env in ENV_NAMES]))
        for method in BANKS
    }
    winner = min(CANDIDATES, key=lambda method: (scores[method], parameter_count(method), method))
    eligible = scores[winner] < scores[ANCHOR]
    return dict(
        eligible=eligible,
        selected_candidate=winner if eligible else None,
        best_candidate_even_if_ineligible=winner,
        scores=scores,
        selected_score=scores[winner] if eligible else None,
        anchor_score=scores[ANCHOR],
        criterion="Equal-task mean regret/round; lower parameter count then label break exact score ties; strict anchor improvement required",
    )


def self_check():
    expected = {ANCHOR: 79821, "three_widths": 19110, "three_rates": 11025, "single25": 3675}
    assert {key: parameter_count(key) for key in BANKS} == expected
    rows = [
        dict(method=method, environment=env, regret_rate=0.2 if method == ANCHOR else 0.1)
        for method in BANKS
        for env in ENV_NAMES
    ]
    assert select(rows)["selected_candidate"] == "single25"
    for row in rows:
        row["regret_rate"] = 0.2
    assert not select(rows)["eligible"]
    from neuralbandit.agents.committee import Committee

    for label, (widths, rates) in BANKS.items():
        committee = Committee(
            20, 7, dict(hidden_sizes=widths, learning_rates=rates), np.random.default_rng(0)
        )
        assert sum(g["w1"].size + g["w2"].size for g in committee.groups) == expected[label]
    assert (4 + 2 * (4 + 1)) == 14
    fake = [
        dict(method=method, environment=env, seed=seed, regret=value)
        for method, value in [(ANCHOR, 10.0), ("single25", 5.0)]
        for env in ENV_NAMES
        for seed in range(10)
    ]
    contrast = paired(fake, "aggregate", ANCHOR, "single25")
    assert contrast["mean_benefit"] == 5 and contrast["ci_low"] == 5
    assert contrast["wins"] == 10 and contrast["sign_p"] == 2 / 1024
    return dict(status="passed", parameter_counts=expected, real_outcomes_accessed=False)


def freeze(phase):
    config_path, plan_path = locations(phase)
    if config_path.exists() or plan_path.exists():
        raise FileExistsError("Refusing to overwrite a frozen V5 phase")
    self_check()
    original = ROOT / "configs/confirmation_v3.yaml"
    cfg = yaml.safe_load(original.read_text())
    cfg.update(
        experiment=f"optimization_v5_{phase}",
        track="extension",
        seeds=list(range(9000, 9005) if phase == "development" else range(9100, 9110)),
        horizon=10000 if phase == "development" else 20000,
    )
    cfg["environments"] = deepcopy(ENVS)
    cfg["logging"] = dict(
        interval=500, checkpoint_interval=5000, diagnostics=True, full_round_trace=False
    )
    variants = {}
    for label, (widths, rates) in BANKS.items():
        variants[label] = dict(
            label=label,
            overrides=dict(
                agent=dict(
                    importance_weighting="none",
                    committee=dict(hidden_sizes=widths, learning_rates=rates),
                )
            ),
        )
    variants["nb2_original_matched"] = dict(
        label="nb2_original_matched",
        overrides=dict(
            agent=dict(
                importance_weighting="conditional_behavior",
            )
        ),
    )
    variants["linucb"] = dict(
        label="linucb",
        overrides=dict(
            agent=dict(
                name="linucb",
                alpha=1.0,
                fit_intercept=True,
            )
        ),
    )
    selection_path = ROOT / "artifacts/optimization_v5_development_analysis/selection.json"
    selection = None
    if phase == "development":
        methods = [ANCHOR, *CANDIDATES]
    else:
        dev_plan, _ = verify("development")
        selection = json.loads(selection_path.read_text())
        review_path = selection_path.parent / "review.json"
        integrity = json.loads((selection_path.parent / "integrity.json").read_text())
        for name, expected in integrity.items():
            if sha256(selection_path.parent / name) != expected:
                raise ValueError("Development analysis changed after selection")
        if selection["development_plan_sha256"] != sha256(locations("development")[1]):
            raise ValueError("Selection is not tied to the frozen development plan")
        if selection["code_hash"] != dev_plan["code_hash"] or not selection["eligible"]:
            raise ValueError("No eligible candidate: negative stopping rule, no confirmation")
        for item in selection["input_files"]:
            path = Path(item["path"])
            path = path if path.is_absolute() else ROOT / path
            if sha256(path) != item["sha256"]:
                raise ValueError("Development raw evidence changed after selection")
        if (
            json.loads(review_path.read_text())["selection"]["selected_candidate"]
            != selection["selected_candidate"]
        ):
            raise ValueError("Development selection mismatch")
        methods = [ANCHOR, selection["selected_candidate"], "nb2_original_matched", "linucb"]
    cfg["variants"] = [variants[method] for method in methods]
    used = set(cfg["seeds"])
    for file in (ROOT / "runs").rglob("summary.json"):
        if json.loads(file.read_text()).get("seed") in used:
            raise ValueError(f"Planned V5 seed already exposed: {file}")
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    configs = resolve_configs(config_path)
    identity = code_identity()
    records = [
        dict(
            run_id=run_identity(config, identity["code_hash"]),
            config_hash=canonical_hash(config),
            method=config["agent"]["label"],
            environment=config["environment"]["label"],
            seed=config["seeds"][0],
            horizon=config["horizon"],
        )
        for config in configs
    ]
    assert len(records) == (80 if phase == "development" else 160)
    assert len({record["run_id"] for record in records}) == len(records)
    plan = dict(
        schema_version=1,
        phase=phase,
        status="frozen_before_phase_outcomes",
        declared_at_utc=datetime.now(UTC).isoformat(),
        code_hash=identity["code_hash"],
        script_sha256=sha256(Path(__file__)),
        helper_sha256=sha256(Path(__file__).with_name("analyze_methodology_study.py")),
        config_sha256=sha256(config_path),
        original_config_sha256=sha256(original),
        resolved_configs_hash=canonical_hash(configs),
        records=records,
        methods=methods,
        n_runs=len(records),
        total_rounds=sum(record["horizon"] for record in records),
        seeds=cfg["seeds"],
        horizon=cfg["horizon"],
        environments=ENVS,
        horizon_transfer="Development at10000 rounds; independent confirmation at20000 rounds fixed before development outcomes",
        candidate_banks=BANKS,
        neural_parameter_counts={key: parameter_count(key) for key in BANKS},
        selection_rule="Equal-task mean final regret/round; ties exactly equal use parameter count then label; candidate qualifies only if strictly lower than full15 UNW",
        negative_stop="If no candidate qualifies, report negative development and stop; no grid expansion or confirmation",
        planned_confirmatory_design=dict(
            seeds=list(range(9100, 9110)),
            horizon=20000,
            tasks=ENVS,
            methods="Selected candidate, full15 UNW, matched conditional NB2, LinUCB",
            primary="Equal-task mean cumulative pseudo-regret per seed: full15 UNW minus selected candidate",
            independent_units="10 seed clusters, each containing all four task outcomes",
            support_rule="positive mean AND whole-seed bootstrap95%CI strictly above0 AND two-sided sign p<.05",
            bootstrap_resamples=10000,
            bootstrap_seed=1729,
            secondary="Four task-specific anchor contrasts plus each of NB2/LinUCB versus selected across aggregate+four tasks;14 Holm-adjusted sign tests; CIs unadjusted",
        ),
        costs="Max80dev/0.8M +160confirm/3.2M =240runs/4Mrounds; one worker; no extra seeds",
        information_boundary="Only context and chosen-action scalar reward enter learners; conditional means/unchosen outcomes evaluator-only",
        interpretation="Total algorithm effects: bank/model sampling and initialization change; not a causal isolation of removing a fixed initialized member",
        timing="Shared-host elapsed seconds including diagnostics are descriptive; parameter counts are exact; no isolated speed benchmark",
        novelty="Finite-grid efficiency modification, not new contextual-bandit theory or modern neural baseline",
    )
    if selection:
        plan.update(
            selected_candidate=selection["selected_candidate"],
            selection_sha256=sha256(selection_path),
            development_plan_sha256=sha256(locations("development")[1]),
        )
    dump(plan_path, plan)
    return dict(phase=phase, plan=str(plan_path), runs=len(records), rounds=plan["total_rounds"])


def verify(phase):
    config_path, plan_path = locations(phase)
    plan = json.loads(plan_path.read_text())
    if code_identity()["code_hash"] != plan["code_hash"]:
        raise ValueError("Scientific code changed after freeze")
    if sha256(Path(__file__)) != plan["script_sha256"]:
        raise ValueError("Executed protocol/analyzer changed after freeze")
    if sha256(Path(__file__).with_name("analyze_methodology_study.py")) != plan["helper_sha256"]:
        raise ValueError("Analysis helper changed after freeze")
    if sha256(config_path) != plan["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    configs = resolve_configs(config_path)
    if canonical_hash(configs) != plan["resolved_configs_hash"]:
        raise ValueError("Resolved configuration matrix changed")
    if phase == "confirmation":
        if (
            sha256(ROOT / "artifacts/optimization_v5_development_analysis/selection.json")
            != plan["selection_sha256"]
        ):
            raise ValueError("Selected development result changed")
    return plan, configs


def paired(rows, env, control, candidate):
    selected = {}
    baseline = {}
    for label, values in [(candidate, selected), (control, baseline)]:
        groups = defaultdict(list)
        for row in rows:
            if row["method"] == label and (env == "aggregate" or row["environment"] == env):
                groups[row["seed"]].append(row["regret"])
        expected_tasks = 4 if env == "aggregate" else 1
        if any(len(values) != expected_tasks for values in groups.values()):
            raise ValueError("Incomplete task cluster")
        values.update({seed: float(np.mean(values)) for seed, values in groups.items()})
    boot = paired_bootstrap(selected, baseline, bootstrap_samples=10000, seed=1729)
    difference = np.array(boot["differences"])
    return dict(
        environment=env,
        control=control,
        candidate=candidate,
        n_pairs=len(difference),
        mean_benefit=boot["mean_difference"],
        ci_low=boot["confidence_interval"][0],
        ci_high=boot["confidence_interval"][1],
        relative_benefit=boot["mean_difference"] / np.mean(list(baseline.values())),
        wins=int((difference > 0).sum()),
        ties=int((difference == 0).sum()),
        losses=int((difference < 0).sum()),
        sign_p=exact_sign_p(difference),
        holm_p=None,
        seeds=";".join(map(str, sorted(selected))),
        seed_benefits=";".join(map(str, difference.tolist())),
    )


def analyze(phase, input_root, output):
    if output.exists():
        raise FileExistsError("Choose a new analysis output")
    plan, _ = verify(phase)
    records, warnings, _ = discover_runs([input_root])
    if warnings:
        raise ValueError(f"Unexpected incomplete records: {warnings}")
    expected = {item["run_id"]: item for item in plan["records"]}
    if {rec.summary["run_id"] for rec in records} != set(expected) or len(records) != len(expected):
        raise ValueError("Incomplete/extra/duplicate experiment matrix")
    per_seed, provenance, worlds, curves = [], [], defaultdict(set), defaultdict(list)
    for record in records:
        summary = record.summary
        target = expected[summary["run_id"]]
        if (
            summary["code_hash"] != plan["code_hash"]
            or summary["config_hash"] != target["config_hash"]
        ):
            raise ValueError("Source/config mismatch")
        if (
            canonical_hash(summary["config"]) != target["config_hash"]
            or summary["completed_rounds"] != target["horizon"]
        ):
            raise ValueError("Resolved config or completion mismatch")
        checkpoint = load_checkpoint(record.path / "checkpoint.pt")
        if checkpoint["completed_rounds"] != target["horizon"] or any(
            checkpoint[key] != summary[key] for key in ["code_hash", "config_hash", "data_hash"]
        ):
            raise ValueError("Checkpoint mismatch")
        rewards, regrets = np.asarray(checkpoint["rewards"]), np.asarray(checkpoint["regrets"])
        if len(rewards) != target["horizon"] or len(regrets) != len(rewards):
            raise ValueError("Wrong trace length")
        if (
            not np.isfinite(rewards).all()
            or not np.isfinite(regrets).all()
            or np.any((rewards < 0) | (rewards > 1))
            or np.any((regrets < 0) | (regrets > 1))
        ):
            raise ValueError("Invalid trace")
        if not np.isclose(
            regrets.sum(), summary["cumulative_regret"], atol=1e-6, rtol=0
        ) or not np.isclose(rewards.sum(), summary["cumulative_reward"], atol=1e-6, rtol=0):
            raise ValueError("Trace/summary disagreement")
        env, method, seed = summary["environment"], summary["algorithm"], summary["seed"]
        worlds[env, seed].add(summary["data_hash"])
        row = dict(
            environment=env,
            method=method,
            seed=seed,
            run_id=summary["run_id"],
            horizon=summary["horizon"],
            **curve_metrics(rewards, regrets),
            elapsed_seconds=summary["elapsed_seconds"],
        )
        if method != "linucb":
            widths, rates = BANKS[ANCHOR if method == "nb2_original_matched" else method]
            row.update(
                committee_members=len(widths) * len(rates),
                trainable_reward_parameters=parameter_count(method),
            )
            with np.load(record.path / "diagnostics.npz", allow_pickle=False) as archive:
                data = dict(archive)
            validate_rich(data)
            q = data["model_probabilities"]
            row["prediction_mse"] = float((q * data["model_brier_excess"]).sum(1).mean())
            row["extreme_output_saturation"] = float(
                (q * data["model_saturation_fraction"]).sum(1).mean()
            )
        else:
            row.update(committee_members=0, trainable_reward_parameters=7 * 21)
        per_seed.append(row)
        indices = np.unique(np.r_[0, np.arange(499, len(regrets), 500), len(regrets) - 1])
        curves[env, method].append((indices + 1, np.cumsum(regrets)[indices]))
        for name in [
            "summary.json",
            "checkpoint.pt",
            "diagnostics.npz",
            "manifest.json",
            "metrics.csv",
            "config.resolved.yaml",
        ]:
            path = record.path / name
            if path.is_file():
                provenance.append(
                    dict(
                        path=path.relative_to(ROOT).as_posix()
                        if path.is_relative_to(ROOT)
                        else str(path),
                        sha256=sha256(path),
                    )
                )
    if any(len(values) != 1 for values in worlds.values()):
        raise ValueError("Methods do not share paired worlds")
    if set(worlds) != {(env, seed) for env in ENV_NAMES for seed in plan["seeds"]}:
        raise ValueError("World/seed coverage differs")
    means = []
    for env in ["aggregate", *ENV_NAMES]:
        for method in plan["methods"]:
            selected = [
                row
                for row in per_seed
                if row["method"] == method and (env == "aggregate" or row["environment"] == env)
            ]
            result = dict(
                environment=env,
                method=method,
                seed_clusters=len(plan["seeds"]),
                committee_members=selected[0]["committee_members"],
                trainable_reward_parameters=selected[0]["trainable_reward_parameters"],
            )
            for field in [
                "regret",
                "reward",
                "regret_rate",
                "reward_rate",
                "elapsed_seconds",
                "prediction_mse",
                "extreme_output_saturation",
            ]:
                if field in selected[0]:
                    grouped = defaultdict(list)
                    for row in selected:
                        grouped[row["seed"]].append(row[field])
                    values = [np.mean(grouped[seed]) for seed in sorted(grouped)]
                    result[field + "_mean"] = float(np.mean(values))
                    result[field + "_seed_sd"] = float(np.std(values, ddof=1))
            means.append(result)
    selection = select(per_seed) if phase == "development" else None
    comparisons, primary = [], None
    if phase == "confirmation":
        candidate = plan["selected_candidate"]
        primary = paired(per_seed, "aggregate", ANCHOR, candidate)
        primary["primary"] = True
        secondary = [paired(per_seed, env, ANCHOR, candidate) for env in ENV_NAMES]
        secondary += [
            paired(per_seed, env, control, candidate)
            for control in ["nb2_original_matched", "linucb"]
            for env in ["aggregate", *ENV_NAMES]
        ]
        assert len(secondary) == 14
        for comparison, adjusted in zip(
            secondary, holm_adjust([item["sign_p"] for item in secondary]), strict=True
        ):
            comparison.update(primary=False, holm_p=adjusted)
        comparisons = [primary, *secondary]
    output.mkdir(parents=True)
    csv_write(
        output / "per_seed.csv",
        sorted(per_seed, key=lambda row: (row["environment"], row["method"], row["seed"])),
    )
    csv_write(output / "method_means.csv", means)
    if comparisons:
        csv_write(output / "paired_comparisons.csv", comparisons)
    if selection:
        dump(
            output / "selection.json",
            dict(
                **selection,
                code_hash=plan["code_hash"],
                development_plan_sha256=sha256(locations(phase)[1]),
                analysis_script_sha256=sha256(Path(__file__)),
                input_files=provenance,
            ),
        )
    figures = []
    for env in ENV_NAMES:
        fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        for method in plan["methods"]:
            values = curves[env, method]
            y = np.array([pair[1] for pair in values])
            (line,) = axis.plot(values[0][0], y.mean(0), label=method)
            axis.fill_between(
                values[0][0],
                y.mean(0) - y.std(0, ddof=1),
                y.mean(0) + y.std(0, ddof=1),
                color=line.get_color(),
                alpha=0.1,
            )
        axis.set(
            title=f"V5 {phase}: {env}", xlabel="Rounds", ylabel="Cumulative expected pseudo-regret"
        )
        axis.legend(fontsize=7)
        name = f"{env}.png"
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
        figures.append(name)
    supported = bool(
        primary
        and primary["mean_benefit"] > 0
        and primary["ci_low"] > 0
        and primary["sign_p"] < 0.05
    )
    report = dict(
        phase=phase,
        n_runs=len(per_seed),
        total_rounds=plan["total_rounds"],
        code_hash=plan["code_hash"],
        plan_sha256=sha256(locations(phase)[1]),
        script_sha256=sha256(Path(__file__)),
        selection=selection,
        primary=primary,
        primary_supported=supported if phase == "confirmation" else None,
        comparisons=comparisons,
        secondary_holm_family=14 if phase == "confirmation" else 0,
        provenance=provenance,
        figures=figures,
        limits=[
            "Bank size changes also change initialization and sampled-model decisions; total algorithm contrast, not isolated removal of fixed members.",
            "Development10k and confirmation20k horizons were fixed before development outcomes; cannot pool phases.",
            "Aggregate inference resamples whole seeds with four task outcomes kept together; task contrasts are secondary.",
            "Shared-host elapsed time includes diagnostics and contention; exact parameter count does not equal measured process memory.",
            "LinUCB parameter count lists reward coefficients, excluding its covariance state; no apples-to-apples resident-memory claim.",
            "No new regret guarantee, calibrated uncertainty, modern neural baseline, real-data optimization claim or general superiority follows.",
        ],
    )
    dump(output / "review.json", report)
    lines = [
        f"# V5 {phase} committee efficiency study",
        "",
        f"Completed {len(per_seed)} runs / {plan['total_rounds']:,} rounds.",
        "",
    ]
    if selection:
        lines += [
            f"Selected candidate: **{selection['selected_candidate']}**; eligible: **{selection['eligible']}**. Selection uses equal-task regret, not runtime.",
            "",
        ]
    if primary:
        lines += [
            f"Primary equal-task seed-mean regret reduction: **{primary['mean_benefit']:.3f}**,95%CI[{primary['ci_low']:.3f},{primary['ci_high']:.3f}],sign p={primary['sign_p']:.6g}; frozen rule supported: **{supported}**.",
            "",
        ]
    lines += [
        "| Task | Method | Mean regret | Mean seconds | Members | Reward parameters |",
        "|---|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row['environment']} | {row['method']} | {row['regret_mean']:.3f} | {row['elapsed_seconds_mean']:.3f} | {row['committee_members']} | {row['trainable_reward_parameters']} |"
        for row in means
    ]
    lines += ["", "## Limits", ""] + ["- " + item for item in report["limits"]]
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(
        output / "integrity.json",
        {path.name: sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
    )
    return dict(
        phase=phase,
        selection=selection,
        primary=primary,
        primary_supported=report["primary_supported"],
        output=str(output),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "self-check",
            "freeze-development",
            "run-development",
            "analyze-development",
            "freeze-confirmation",
            "run-confirmation",
            "analyze-confirmation",
        ],
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "self-check":
        outcome = self_check()
    else:
        action, phase = args.stage.split("-", 1)
        if action == "freeze":
            outcome = freeze(phase)
        elif action == "run":
            _, configs = verify(phase)
            root = args.input or ROOT / f"runs/optimization_v5_{phase}"
            values = execute_sweep(configs, root, 1, True, None)
            outcome = dict(
                phase=phase, runs=len(values), statuses=sorted({row["status"] for row in values})
            )
        else:
            outcome = analyze(
                phase,
                args.input or ROOT / f"runs/optimization_v5_{phase}",
                args.output or ROOT / f"artifacts/optimization_v5_{phase}_analysis",
            )
    print(json.dumps(outcome, indent=2))

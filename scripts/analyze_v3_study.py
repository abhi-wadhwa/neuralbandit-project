"""Frozen-matrix V3 development selection and separate final paired evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_methodology_study import (
    curve_metrics,
    exact_sign_p,
    holm_adjust,
    validate_rich,
    write_csv,
)

from neuralbandit.analysis.aggregate import discover_runs, sha256
from neuralbandit.analysis.statistics import paired_bootstrap
from neuralbandit.checkpoint import load_checkpoint
from neuralbandit.config import canonical_hash

CANDIDATES = tuple(
    sorted(
        prefix + loss + suffix
        for prefix in ("normalized_", "unweighted_")
        for loss in ("mse", "bce")
        for suffix in ("", "_hidden")
    )
)
ENVIRONMENTS = {"synthetic_stationary", "synthetic_irregular"}


def snapshot_identity(root):
    root = Path(root).resolve()
    if not (root / "src/neuralbandit/runner.py").is_file() or not all(
        (root / p).is_file() for p in ("pyproject.toml", "uv.lock")
    ):
        raise ValueError("Source snapshot needs src/neuralbandit, pyproject.toml and uv.lock")
    files = sorted((root / "src").rglob("*.py")) + [root / "pyproject.toml", root / "uv.lock"]
    digest = hashlib.sha256()
    mapping = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode())
        digest.update(path.read_bytes())
        mapping[relative] = sha256(path)
    return digest.hexdigest(), mapping


def opposite_weighting(label):
    if label not in CANDIDATES:
        raise ValueError("Candidate is outside the declared eight-cell grid")
    return (
        "unweighted_" + label.removeprefix("normalized_")
        if label.startswith("normalized_")
        else "normalized_" + label.removeprefix("unweighted_")
    )


def final_methods(candidate, baseline):
    return sorted({candidate, baseline, "normalized_mse", opposite_weighting(candidate), "linucb"})


def final_pairs(candidate, baseline):
    methods = final_methods(candidate, baseline)
    pairs = {(baseline, method) for method in methods if method != baseline}
    pairs |= {(control, candidate) for control in methods if control not in (baseline, candidate)}
    return sorted(pairs)


def scientific_config_hash(config):
    """Exclude only phase/replicate/method identity, retaining environment and logging."""
    return canonical_hash(
        {k: v for k, v in config.items() if k not in {"agent", "experiment", "seeds", "track"}}
    )


def select_candidate(rows, baseline, candidates=CANDIDATES):
    """Mean within environment, then equal environment mean; strictly beat anchor."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["algorithm"] in {*candidates, baseline}:
            cell = grouped[row["algorithm"]][row["environment"]]
            if row["seed"] in cell:
                raise ValueError("Duplicate selection replicate")
            cell[row["seed"]] = row["regret"] / row["horizon"]
    if set(grouped) != {*candidates, baseline}:
        raise ValueError("Missing selection method")
    coverage = {(env, seed) for env, values in grouped[baseline].items() for seed in values}
    for label, envs in grouped.items():
        if {(env, seed) for env, values in envs.items() for seed in values} != coverage:
            raise ValueError(f"Selection coverage differs: {label}")
    scores = {
        label: float(np.mean([np.mean(list(values.values())) for values in envs.values()]))
        for label, envs in grouped.items()
    }
    winner = min(candidates, key=lambda label: (scores[label], label))
    selected = winner if scores[winner] < scores[baseline] else None
    return dict(
        candidate=selected,
        best_candidate_even_if_ineligible=winner,
        candidate_scores={k: scores[k] for k in candidates},
        anchor_score=scores[baseline],
        selected_score=scores[selected] if selected else None,
        eligible=selected is not None,
        rule="minimum equal-environment mean per-seed final pseudo-regret/round; lexicographic exact tie; strictly lower than anchor",
    )


def validate_plan(
    records, provenance, plan, snapshot, mode, baseline, selection=None, primary_candidate=None
):
    source_hash, mapping = snapshot_identity(snapshot)
    if source_hash != plan["code_hash"] or mapping != plan["source_files"]:
        raise ValueError("Frozen source snapshot differs from plan")
    if {r.summary["code_hash"] for r in records} != {source_hash}:
        raise ValueError("Mixed code hashes or run source differs from frozen snapshot")
    summaries = {r.summary["run_id"]: r.summary for r in records}
    configs = []
    for item in provenance:
        if item["kind"] == "sweep_manifest":
            manifest = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
            if manifest.get("status") != "completed" or manifest.get("code_hash") != source_hash:
                raise ValueError("Sweep manifest incomplete or source mismatch")
            configs.extend(summaries[x["run_id"]]["config"] for x in manifest["expected"])
    if len(configs) != len(records) or canonical_hash(configs) != plan["resolved_configs_hash"]:
        raise ValueError("Resolved configurations do not match frozen plan/order")
    if len(records) != plan["runs"] or sum(r.summary["horizon"] for r in records) != plan["rounds"]:
        raise ValueError("Frozen run/round matrix differs")
    seeds = {r.summary["seed"] for r in records}
    if seeds != set(plan["seeds"]):
        raise ValueError("Seeds differ from frozen plan")
    if mode != "smoke" and seeds != set(
        range(5000, 5010) if mode == "development" else range(6000, 6020)
    ):
        raise ValueError("Wrong development/final seed cohort")
    if len({r.summary["config"]["experiment"] for r in records}) != 1:
        raise ValueError("Do not pool study versions")
    if len({r.summary["track"] for r in records}) != 1:
        raise ValueError("Do not pool tracks")
    if mode != "smoke" and {r.summary["environment"] for r in records} != ENVIRONMENTS:
        raise ValueError("Missing declared environment")
    if mode != "smoke":
        for env in ENVIRONMENTS:
            if {r.summary["seed"] for r in records if r.summary["environment"] == env} != seeds:
                raise ValueError("Each environment must contain the full seed cohort")
    agent_hashes = defaultdict(set)
    scientific_hashes = defaultdict(set)
    environment_hashes = defaultdict(set)
    seen = set()
    for r in records:
        s = r.summary
        config = s["config"]
        if (
            config["seeds"] != [s["seed"]]
            or s["horizon"] != config["horizon"]
            or s["algorithm"] != config["agent"]["label"]
            or s["environment"] != config["environment"]["label"]
            or s["track"] != config["track"]
        ):
            raise ValueError("Summary metadata disagrees with hashed configuration")
        replicate = (s["environment"], s["algorithm"], s["seed"])
        if replicate in seen:
            raise ValueError("Duplicate environment/method/seed")
        seen.add(replicate)
        if s.get("schema_version") != 1 or canonical_hash(s["config"]) != s["config_hash"]:
            raise ValueError("Invalid run schema/config hash")
        if canonical_hash(dict(config=s["config"], code_hash=s["code_hash"]))[:20] != s["run_id"]:
            raise ValueError("Run identity does not match resolved config/source")
        agent_hashes[s["algorithm"]].add(canonical_hash(s["config"]["agent"]))
        scientific_hashes[s["environment"]].add(scientific_config_hash(config))
        env_hash = canonical_hash({k: v for k, v in config["environment"].items() if k != "label"})
        if env_hash != s["environment_config_hash"]:
            raise ValueError("Environment summary hash disagrees with configuration")
        environment_hashes[s["environment"]].add(env_hash)
    if any(len(values) != 1 for values in agent_hashes.values()):
        raise ValueError("One algorithm label mixes configurations")
    agent_hashes = {label: next(iter(values)) for label, values in agent_hashes.items()}
    if any(len(values) != 1 for values in scientific_hashes.values()) or any(
        len(values) != 1 for values in environment_hashes.values()
    ):
        raise ValueError("Methods differ in environment/horizon/logging scientific settings")
    scientific_hashes = {env: next(iter(values)) for env, values in scientific_hashes.items()}
    environment_hashes = {env: next(iter(values)) for env, values in environment_hashes.items()}
    if mode in ("development", "smoke"):
        expected = {*CANDIDATES, baseline, "linucb"}
    else:
        if not selection or selection.get("candidate") is None or not selection.get("eligible"):
            raise ValueError("Final mode requires an eligible frozen development selection")
        if primary_candidate != selection["candidate"] or selection["baseline"] != baseline:
            raise ValueError("Final primary/baseline differs from development selection")
        if (
            scientific_hashes != selection["scientific_config_hashes"]
            or environment_hashes != selection["environment_config_hashes"]
        ):
            raise ValueError("Final environment/horizon/logging settings differ from development")
        if selection["code_hash"] != source_hash:
            raise ValueError("Final source differs from selected development version")
        if selection["analysis_script_sha256"] != sha256(Path(__file__)):
            raise ValueError("Analyzer changed after development selection")
        helper = Path(__file__).with_name("analyze_methodology_study.py")
        if selection["analysis_helper_hashes"] != {
            "scripts/analyze_methodology_study.py": sha256(helper)
        }:
            raise ValueError("Analysis helper changed after development selection")
        if selection["analysis_protocol_sha256"] != sha256(
            Path(__file__).parents[1] / "docs/v3_analysis_protocol.md"
        ):
            raise ValueError("Analysis protocol changed after development selection")
        if seeds & set(selection["development_seeds"]):
            raise ValueError("Development and final seeds overlap")
        expected = set(final_methods(primary_candidate, baseline))
        if any(
            agent_hashes.get(label) != selection["agent_config_hashes"].get(label)
            for label in expected
        ):
            raise ValueError("Final agent settings differ from development selection/controls")
        for item in selection["selection_input_files"]:
            if not Path(item["path"]).is_file() or sha256(Path(item["path"])) != item["sha256"]:
                raise ValueError("Selection input provenance changed")
    if set(agent_hashes) != expected:
        raise ValueError(f"Algorithm matrix differs: expected {sorted(expected)}")
    return source_hash, agent_hashes, scientific_hashes, environment_hashes


def analyze(
    inputs, output, mode, baseline, plan_path, snapshot, primary_candidate=None, selection_path=None
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    selection = (
        json.loads(Path(selection_path).read_text(encoding="utf-8")) if selection_path else None
    )
    if mode == "final":
        required = {
            "analysis_script_sha256",
            "analysis_helper_hashes",
            "analysis_protocol_sha256",
            "selection_sha256",
            "regret_pairs",
            "baseline",
            "primary_method",
            "primary_environment",
            "secondary_holm_family",
        }
        if not required <= set(plan):
            raise ValueError("Final plan lacks required frozen analysis/selection fields")
        if not selection_path or sha256(Path(selection_path)) != plan["selection_sha256"]:
            raise ValueError("Development selection file differs from final plan")
        if (
            selection.get("schema_version") != 1
            or selection.get("status") != "frozen_development_selection"
        ):
            raise ValueError("Invalid development selection schema/status")
    if mode == "final" and not primary_candidate and selection:
        primary_candidate = selection.get("candidate")
    if plan.get("analysis_script_sha256") and plan["analysis_script_sha256"] != sha256(
        Path(__file__)
    ):
        raise ValueError("Analyzer differs from frozen plan")
    helper_hashes = {
        "scripts/analyze_methodology_study.py": sha256(
            Path(__file__).with_name("analyze_methodology_study.py")
        )
    }
    if plan.get("analysis_helper_hashes") and plan["analysis_helper_hashes"] != helper_hashes:
        raise ValueError("Imported analysis helper differs from frozen plan")
    if plan.get("analysis_protocol_sha256") and plan["analysis_protocol_sha256"] != sha256(
        Path(__file__).parents[1] / "docs/v3_analysis_protocol.md"
    ):
        raise ValueError("Analysis protocol differs from frozen plan")
    records, warnings, sources = discover_runs([Path(p) for p in inputs])
    source_hash, agent_hashes, scientific_hashes, environment_hashes = validate_plan(
        records, sources, plan, snapshot, mode, baseline, selection, primary_candidate
    )
    sources.append(dict(path=str(plan_path), sha256=sha256(plan_path), kind="frozen_plan"))
    for relative, expected in plan["source_files"].items():
        sources.append(
            dict(
                path=str((Path(snapshot) / relative).resolve()),
                sha256=expected,
                kind="frozen_source",
            )
        )
    if selection_path:
        sources.append(
            dict(
                path=str(Path(selection_path).resolve()),
                sha256=sha256(Path(selection_path)),
                kind="development_selection",
            )
        )
    rows, model_rows = [], []
    curves = defaultdict(list)
    for rec in records:
        s = rec.summary
        common = dict(
            environment=s["environment"],
            algorithm=s["algorithm"],
            seed=s["seed"],
            run_id=s["run_id"],
        )
        cp = rec.path / "checkpoint.pt"
        checkpoint = load_checkpoint(cp)
        if checkpoint["completed_rounds"] != s["horizon"] or any(
            checkpoint[k] != s[k] for k in ("code_hash", "config_hash", "data_hash")
        ):
            raise ValueError("Checkpoint identity/completion mismatch")
        rewards, regrets = np.asarray(checkpoint["rewards"]), np.asarray(checkpoint["regrets"])
        if (
            len(rewards) != s["horizon"]
            or len(regrets) != len(rewards)
            or not np.isfinite(rewards).all()
            or not np.isfinite(regrets).all()
        ):
            raise ValueError("Invalid per-round arrays")
        if not np.isclose(rewards.sum(), s["cumulative_reward"]) or not np.isclose(
            regrets.sum(), s["cumulative_regret"]
        ):
            raise ValueError("Checkpoint final counters disagree")
        if np.any((rewards < 0) | (rewards > 1)) or np.any((regrets < 0) | (regrets > 1)):
            raise ValueError("Per-round reward/regret outside [0,1]")
        row = {
            **common,
            **curve_metrics(rewards, regrets),
            "horizon": s["horizon"],
            "elapsed_seconds": s["elapsed_seconds"],
            "rounds_per_second": s["rounds_per_second"],
            "expected_reward": s["expected_cumulative_reward"],
            "expected_minus_fixed_action": s["expected_cumulative_reward"]
            - s["best_fixed_action_expected_reward"],
        }
        if not np.isclose(
            s["dynamic_oracle_expected_reward"] - row["expected_reward"], row["regret"]
        ):
            raise ValueError("Expected-reward comparator identity fails")
        sources.append(dict(path=str(cp.resolve()), sha256=sha256(cp), kind="checkpoint"))
        if s["config"]["agent"]["name"] != "linucb":
            file = rec.path / "diagnostics.npz"
            with np.load(file, allow_pickle=False) as loaded:
                data = dict(loaded)
            validate_rich(data)
            expected_rounds = np.unique(
                np.r_[
                    np.arange(0, s["horizon"], s["config"]["logging"]["interval"]), s["horizon"] - 1
                ]
            )
            if not np.array_equal(data["rounds"], expected_rounds):
                raise ValueError("Diagnostic timestamps differ from declared logging grid")
            sources.append(dict(path=str(file.resolve()), sha256=sha256(file), kind="diagnostics"))
            q = data["model_probabilities"]
            for field in ("model_brier_excess", "model_saturation_fraction"):
                row[field + "_unweighted"] = float(data[field].mean())
                row[field + "_weighted"] = float((q * data[field]).sum(1).mean())
            for field in (
                "bank_approximation_gap",
                "selector_opportunity_gap",
                "exploration_cost",
                "weighted_action_disagreement",
                "effective_model_count",
            ):
                row[field] = float(data[field].mean())
            committee = s["config"]["agent"]["committee"]
            specs = [
                (width, lr)
                for width in committee["hidden_sizes"]
                for lr in committee["learning_rates"]
            ]
            norm = s["network_step_diagnostics"]
            state = checkpoint["update_norm_state"]
            if (
                norm is None
                or state is None
                or state["count"] != s["horizon"]
                or len(specs) != q.shape[1]
            ):
                raise ValueError("Missing/incomplete actual step-norm diagnostics")
            for field, expected in (
                ("mean_l2_per_model", state["sum"] / s["horizon"]),
                ("max_l2_per_model", state["maximum"]),
                ("fraction_l2_above_one_per_model", state["above_one"] / s["horizon"]),
            ):
                values = np.asarray(norm[field])
                if (
                    values.shape != (len(specs),)
                    or not np.isfinite(values).all()
                    or np.any(values < 0)
                    or not np.allclose(values, expected)
                ):
                    raise ValueError(
                        "Step diagnostics differ from complete checkpoint accumulators"
                    )
            if np.any(np.asarray(norm["fraction_l2_above_one_per_model"]) > 1):
                raise ValueError("Step event fraction exceeds one")
            row.update(
                step_l2_mean_across_models=float(np.mean(norm["mean_l2_per_model"])),
                step_l2_maximum=float(np.max(norm["max_l2_per_model"])),
                step_fraction_above_one_mean=float(
                    np.mean(norm["fraction_l2_above_one_per_model"])
                ),
            )
            for i, (width, lr) in enumerate(specs):
                model_rows.append(
                    {
                        **common,
                        "model_index": i,
                        "width": width,
                        "learning_rate": lr,
                        "step_l2_mean": norm["mean_l2_per_model"][i],
                        "step_l2_maximum": norm["max_l2_per_model"][i],
                        "step_fraction_above_one": norm["fraction_l2_above_one_per_model"][i],
                        "selection_probability_mean": float(q[:, i].mean()),
                        "brier_excess_mean": float(data["model_brier_excess"][:, i].mean()),
                        "saturation_mean": float(data["model_saturation_fraction"][:, i].mean()),
                    }
                )
        rows.append(row)
        indices = np.unique(np.linspace(0, len(regrets) - 1, min(201, len(regrets)), dtype=int))
        curves[(s["environment"], s["algorithm"])].append(
            (indices + 1, np.cumsum(regrets)[indices])
        )
    selection_result = select_candidate(rows, baseline) if mode == "development" else None
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        groups[row["environment"]][row["algorithm"]][row["seed"]] = row
    comparisons, method_means = [], []
    for env, methods in sorted(groups.items()):
        for label, values in sorted(methods.items()):
            numeric = [
                field
                for field, value in next(iter(values.values())).items()
                if isinstance(value, (float, int)) and field not in ("seed", "horizon")
            ]
            summary = dict(
                environment=env,
                algorithm=label,
                n_seeds=len(values),
                horizon=next(iter(values.values()))["horizon"],
            )
            for field in numeric:
                x = np.array([r[field] for r in values.values()])
                summary[field + "_mean"] = float(x.mean())
                summary[field + "_seed_sd"] = float(x.std(ddof=1)) if len(x) > 1 else None
            method_means.append(summary)
        pairs = (
            final_pairs(primary_candidate, baseline)
            if mode == "final"
            else [(baseline, method) for method in sorted(methods) if method != baseline]
        )
        for reference, candidate in pairs:
            for metric, sign in (("regret", -1), ("reward", 1)):
                base, target = methods[reference], methods[candidate]
                stats = paired_bootstrap(
                    {k: sign * r[metric] for k, r in base.items()},
                    {k: sign * r[metric] for k, r in target.items()},
                )
                diffs = np.array(stats["differences"])
                ci = stats["confidence_interval"] or [None, None]
                primary = (
                    mode == "final"
                    and env == "synthetic_irregular"
                    and reference == baseline
                    and candidate == primary_candidate
                    and metric == "regret"
                )
                comparisons.append(
                    dict(
                        environment=env,
                        baseline=reference,
                        candidate=candidate,
                        metric=metric,
                        primary=primary,
                        direction="positive favors candidate",
                        n_pairs=len(diffs),
                        mean_benefit=float(diffs.mean()),
                        ci_low=ci[0],
                        ci_high=ci[1],
                        wins=int((diffs > 0).sum()),
                        ties=int((diffs == 0).sum()),
                        losses=int((diffs < 0).sum()),
                        exact_sign_p=exact_sign_p(diffs),
                        holm_secondary_p=None,
                        seeds=";".join(map(str, stats["seeds"])),
                        seed_benefits=";".join(map(str, stats["differences"])),
                    )
                )
    primary_rows = [c for c in comparisons if c["primary"]]
    if mode == "final" and len(primary_rows) != 1:
        raise ValueError("Expected exactly one primary comparison")
    secondary = (
        [c for c in comparisons if c["metric"] == "regret" and not c["primary"]]
        if mode == "final"
        else []
    )
    for c, value in zip(
        secondary, holm_adjust([c["exact_sign_p"] for c in secondary]), strict=True
    ):
        c["holm_secondary_p"] = value
    if mode == "final" and plan.get("secondary_holm_family") != len(secondary):
        raise ValueError("Secondary family count differs from frozen final plan")
    if mode == "final" and plan.get("primary_method") != primary_candidate:
        raise ValueError("Primary candidate differs from frozen final plan")
    if mode == "final" and (
        plan["baseline"] != baseline
        or plan["primary_environment"] != "synthetic_irregular"
        or canonical_hash(plan["regret_pairs"])
        != canonical_hash(final_pairs(primary_candidate, baseline))
    ):
        raise ValueError(
            "Declared primary/secondary contrast identities differ from frozen final plan"
        )
    output.mkdir(parents=True)
    for name, values in (
        ("per_seed", rows),
        ("method_means", method_means),
        ("paired_comparisons", comparisons),
        ("model_step_diagnostics", model_rows),
    ):
        write_csv(output / f"{name}.csv", values)
    if selection_result:
        selected = selection_result["candidate"]
        selection_out = {
            "schema_version": 1,
            "status": "frozen_development_selection",
            **selection_result,
            "selected_candidate": selected,
            "candidate_score": selection_result["selected_score"],
            "baseline_score": selection_result["anchor_score"],
            "ranking": [
                dict(label=label, score=score)
                for label, score in sorted(
                    selection_result["candidate_scores"].items(),
                    key=lambda item: (item[1], item[0]),
                )
            ],
            "baseline": baseline,
            "development_seeds": sorted({r["seed"] for r in rows}),
            "code_hash": source_hash,
            "resolved_configs_hash": plan["resolved_configs_hash"],
            "agent_config_hashes": agent_hashes,
            "scientific_config_hashes": scientific_hashes,
            "environment_config_hashes": environment_hashes,
            "candidate_agent": next(
                r.summary["config"]["agent"] for r in records if r.summary["algorithm"] == selected
            )
            if selected
            else None,
            "final_methods": final_methods(selected, baseline) if selected else [],
            "final_regret_pairs": final_pairs(selected, baseline) if selected else [],
            "final_secondary_holm_family_size": len(final_pairs(selected, baseline)) * 2 - 1
            if selected
            else 0,
            "analysis_script_sha256": sha256(Path(__file__)),
            "analysis_helper_hashes": helper_hashes,
            "analysis_protocol_sha256": sha256(
                Path(__file__).parents[1] / "docs/v3_analysis_protocol.md"
            ),
            "development_plan_sha256": sha256(plan_path),
            "plan_sha256": sha256(plan_path),
            "input_artifact_hashes": {item["path"]: item["sha256"] for item in sources},
            "selection_input_files": sources,
        }
        (output / "selection.json").write_text(
            json.dumps(selection_out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    figures = []
    for index, env in enumerate(sorted(groups)):
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        for (curve_env, label), replicates in sorted(curves.items()):
            if curve_env != env:
                continue
            y = np.array([r[1] for r in replicates])
            x = replicates[0][0]
            (line,) = ax.plot(x, y.mean(0), label=label)
            if len(y) > 1:
                sd = y.std(0, ddof=1)
                ax.fill_between(
                    x, y.mean(0) - sd, y.mean(0) + sd, alpha=0.08, color=line.get_color()
                )
        ax.set(
            xlabel="Completed rounds",
            ylabel="Cumulative expected pseudo-regret",
            title=f"V3 {mode}: {env}\nMean ± sample SD; bands are not confidence intervals",
        )
        ax.legend(fontsize=7)
        name = f"regret_{index}.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        figures.append(name)
    primary = primary_rows[0] if primary_rows else None
    supported = bool(
        primary
        and primary["mean_benefit"] > 0
        and primary["ci_low"] is not None
        and primary["ci_low"] > 0
        and primary["exact_sign_p"] < 0.05
    )
    warnings += [
        "Online saturation means output probabilities below 1e-6 or above 1-1e-6. Replay/probe saturation at .01/.99 has a different threshold and cannot be compared directly.",
        "Development selection uses final regret only; its selected score is not held-out evidence.",
        "The normalized-MSE control isolates a K-fold update-scale change from the summed-IPS anchor; improvement over that anchor alone does not establish an objective or architecture innovation.",
        "Unweighted training changes the behavior-weighted projection; it is not an unbiased estimate of the original summed-action objective.",
        "BCE scale .25 matches half-MSE output gradient scale only at prediction .5. Hidden-bias variants use zero biases and matching initial weights.",
        "Actual step norms include all updated parameters of the selected action. They depend on model width and parameterization and are not function-space changes or gradient variance.",
        "Separate initial-step geometry probes measure local linearized sensitivity, not observed finite online updates; do not equate them with these all-round step-norm summaries.",
        "Snapshot Brier, saturation, disagreement and current-bank gaps describe each evolving learner trajectory; they do not establish causal mechanisms or calibration.",
        "Final Holm correction covers declared secondary regret contrasts only; realized reward, cost and diagnostic comparisons are descriptive. Bootstrap intervals are unadjusted.",
        "Exact sign tests concern paired sign balance, not the mean-effect null. Preserve all seed effects and the locked primary decision rule.",
        "No historical replication, real-data superiority, new regret guarantee, or broad superiority follows from this short synthetic study.",
    ]
    report = dict(
        schema_version=1,
        mode=mode,
        n_runs=len(records),
        source_hash=source_hash,
        baseline=baseline,
        primary=primary,
        primary_rule_supported=supported if mode == "final" else None,
        selection=selection_result,
        secondary_holm_family_size=len(secondary),
        comparisons=comparisons,
        warnings=warnings,
        source_files=sources,
        figures=figures,
        analysis_script_sha256=sha256(Path(__file__)),
        helper_script_sha256=sha256(Path(__file__).with_name("analyze_methodology_study.py")),
    )
    (output / "review.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# V3 {mode} analysis",
        "",
        f"Validated {len(records)} completed runs against frozen source, resolved configurations, and paired-seed coverage.",
        "",
    ]
    if selection_result:
        lines += [
            f"Selected candidate: **{selection_result['candidate']}**. Anchor score: {selection_result['anchor_score']:.6f} regret/round. Selection is strictly based on equal-environment mean development regret; this is not final evidence.",
            "",
        ]
    if primary:
        lines += [
            f"Primary `{primary_candidate}` versus `{baseline}`, irregular: regret reduction **{primary['mean_benefit']:.3f}**, paired interval [{primary['ci_low']}, {primary['ci_high']}], wins/ties/losses {primary['wins']}/{primary['ties']}/{primary['losses']}, exact sign p={primary['exact_sign_p']:.6g}. Locked primary rule supported: **{supported}**.",
            "",
        ]
    lines += [
        "## Paired regret contrasts",
        "",
        "| Environment | Candidate vs reference | Mean reduction | Interval | Wins/ties/losses | Holm p |",
        "|---|---|---:|---|---|---:|",
    ]
    for c in comparisons:
        if c["metric"] == "regret":
            lines.append(
                f"| {c['environment']} | {c['candidate']} vs {c['baseline']} | {c['mean_benefit']:.3f} | [{c['ci_low']}, {c['ci_high']}] | {c['wins']}/{c['ties']}/{c['losses']} | {c['holm_secondary_p']} |"
            )
    lines += [
        "",
        "`model_step_diagnostics.csv` preserves width and learning rate for each model and seed, including exact all-round mean/max parameter-step norms and fraction above one. Diagnostic scores are sparse pre-update sample means. Aggregate models within seeds before any across-seed uncertainty analysis.",
        "",
        "## Limits",
        "",
    ] + ["- " + w for w in warnings]
    lines += ["", "## Figures", ""] + [f"![{name}]({name})" for name in figures]
    (output / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "integrity.json").write_text(
        json.dumps(
            dict(
                artifacts={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
                source_files=sources,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("development", "final", "smoke"), required=True)
    parser.add_argument("--baseline", default="v2_marginal")
    parser.add_argument("--primary-candidate")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        args.input,
        args.output,
        args.mode,
        args.baseline,
        args.plan,
        args.source_snapshot,
        args.primary_candidate,
        args.selection,
    )
    print(
        json.dumps(
            dict(
                mode=result["mode"],
                n_runs=result["n_runs"],
                selection=result["selection"],
                primary=result["primary"],
                output=str(args.output.resolve()),
            ),
            indent=2,
        )
    )

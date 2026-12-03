"""Extract completed follow-up studies into reviewable paper and talk assets."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUTPUT = PAPER / "generated"
INPUTS = {}
OUTPUTS = {}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def register(relative, expected=None):
    path = ROOT / relative
    current = digest(path)
    if expected is not None and current != expected:
        raise ValueError(f"Changed validated evidence: {relative}")
    if relative in INPUTS and INPUTS[relative] != current:
        raise ValueError(f"Evidence changed during extraction: {relative}")
    INPUTS[relative] = current
    return path


def bind(mapping, prefix=""):
    for relative, expected in mapping.items():
        register(prefix + relative, expected)


def read_json(relative):
    return json.loads(register(relative).read_text(encoding="utf-8"))


def read_csv(relative):
    with register(relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, lines):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUTPUTS[path.relative_to(ROOT).as_posix()] = digest(path)


def number(value, places=1):
    return f"{float(value):,.{places}f}"


def pvalue(value):
    mantissa, exponent = f"{float(value):.2e}".split("e")
    return "$" + mantissa + r"\times10^{" + str(int(exponent)) + "}$"


def reference():
    prefix = "artifacts/reference_v4_analysis"
    audit = read_json("artifacts/reference_v4_independent_validation.json")
    if (
        audit["status"] != "passed"
        or not audit["publication_gate_passed"]
        or audit["completed_runs"] != 100
        or audit["checked_checkpoints"] != 100
        or audit["checkpoint_rounds_observed"] != 250_000_000
    ):
        raise ValueError("Independent reference validation is incomplete")
    bind(audit["input_sha256"])
    record = read_json(f"{prefix}/integrity.json")
    if record["status"] != "all_100_reference_runs_completed_and_checked":
        raise ValueError("Reference study is not complete")
    rows = read_csv(f"{prefix}/method_means.csv")
    lookup = {(r["environment"], r["method"]): r for r in rows}
    methods = {
        "nb2_original": "Reference NB2",
        "nb3": "NB3",
        "banditron": "Banditron",
        "linucb": "LinUCB",
        "linear_cts": "Linear TS",
    }
    lines = []
    for method, name in methods.items():
        stationary = lookup["covtype_stationary", method]
        drift = lookup["covtype_abrupt", method]
        if int(stationary["n_seeds"]) != 10 or int(drift["n_seeds"]) != 10:
            raise ValueError("Reference seed coverage differs")
        lines.append(
            " & ".join(
                [
                    name,
                    number(100 * float(stationary["source_last_100k_accuracy"]), 0),
                    "$"
                    + number(100 * float(stationary["last_100k_accuracy_mean"]), 2)
                    + r"\pm"
                    + number(100 * float(stationary["last_100k_accuracy_sd"]), 2)
                    + "$",
                    number(float(stationary["source_difference_percentage_points"]), 2),
                    "$"
                    + number(100 * float(drift["last_100k_accuracy_mean"]), 2)
                    + r"\pm"
                    + number(100 * float(drift["last_100k_accuracy_sd"]), 2)
                    + "$",
                ]
            )
            + r" \\"
        )
    write("reference_v4_rows.tex", lines)
    publication = read_json("artifacts/reference_v4_publication/manifest.json")
    if publication["status"] != "complete_reference_publication_assets":
        raise ValueError("Reference publication assets are incomplete")
    bind(publication["inputs_sha256"])
    bind(publication["outputs_sha256"], "artifacts/reference_v4_publication/")
    figure = register("artifacts/reference_v4_publication/reference_mistake_curves.pdf")
    if (
        digest(figure)
        != publication["outputs_sha256"][figure.name]
    ):
        raise ValueError("Reference figure differs from its publication manifest")
    (PAPER / "figures").mkdir(exist_ok=True)
    destination = PAPER / "figures/reference_v4_curves.pdf"
    shutil.copyfile(figure, destination)
    OUTPUTS[destination.relative_to(ROOT).as_posix()] = digest(destination)
    return {
        "runs": 100,
        "rounds": 250_000_000,
        "rows": rows,
        "class_balance": class_balance(methods),
    }


def class_balance(methods):
    prefix = "artifacts/reference_v4_class_balance/"
    audit = read_json(prefix + "integrity.json")
    if (
        audit["status"] != "completed_descriptive_exploratory_analysis"
        or audit["runs"] != 100
        or audit["class_cells"] != 700
        or audit["window_rounds"] != 100000
        or audit["inferential_tests"] != 0
    ):
        raise ValueError("Exploratory class-balance diagnostic is incomplete")
    register("scripts/reference_v4_class_balance.py", audit["script_sha256"])
    bind(audit["input_sha256"])
    bind(audit["output_sha256"], prefix)
    rows = read_csv(prefix + "method_means.csv")
    lookup = {(r["environment"], r["method"]): r for r in rows}
    expected = {(env, method) for env in ["covtype_stationary", "covtype_abrupt"] for method in methods}
    if len(rows) != 10 or set(lookup) != expected:
        raise ValueError("Class-balance method/task coverage differs")
    lines = []
    for method, name in methods.items():
        cells = [name]
        for env in ["covtype_stationary", "covtype_abrupt"]:
            row = lookup[env, method]
            if int(row["n_seeds"]) != 10:
                raise ValueError("Class-balance seed coverage differs")
            for metric in ["micro_accuracy", "macro_recall"]:
                mean, sd = row[metric + "_mean"], row[metric + "_sd"]
                cells.append(
                    "$"
                    + number(100 * float(mean), 2)
                    + r"\pm"
                    + number(100 * float(sd), 2)
                    + "$"
                    if mean != "" and sd != ""
                    else "--"
                )
        lines.append(" & ".join(cells) + r" \\")
    write("reference_v4_class_balance_rows.tex", lines)
    return {"scope": audit["scope"], "rows": rows, "inferential_tests": 0}


def extension():
    prefix = "artifacts/extension_v4_analysis"
    audit = read_json("artifacts/extension_v4_validation.json")
    if audit["status"] != "passed" or audit["raw_runs"] != 600:
        raise ValueError("Independent extension validation is incomplete")
    register("scripts/evaluate_v4_validate.py", audit["verifier_sha256"])
    register("artifacts/extension_v4_plan.json", audit["plan_sha256"])
    bind(audit["analysis_artifacts"], prefix + "/")
    report = read_json(f"{prefix}/analysis.json")
    if report["n_runs"] != 600 or report["total_rounds"] != 18_000_000:
        raise ValueError("Extension study is not complete")
    bind({r["path"]: r["sha256"] for r in report["inputs"]})
    rows = read_csv(f"{prefix}/method_means.csv")
    pairs = read_csv(f"{prefix}/paired_comparisons.csv")
    lookup = {(r["environment"], r["method"]): r for r in rows}
    comparisons = {(r["environment"], r["control"]): r for r in pairs}
    names = {
        "synthetic_stationary_default": "Stationary, default",
        "synthetic_irregular_default": "Irregular, default",
        "synthetic_stationary_high": "Stationary, high",
        "synthetic_irregular_high": "Irregular, high",
    }
    environments = [
        "synthetic_stationary_default",
        "synthetic_irregular_default",
        "synthetic_stationary_high",
        "synthetic_irregular_high",
        "covtype_stationary_extension",
        "covtype_abrupt_extension",
    ]
    if {r["environment"] for r in rows} != set(environments):
        raise ValueError("Extension task labels differ from the declared six-task matrix")
    lines, effect_lines = [], []
    for env in environments:
        name = names.get(env, env.replace("_", " "))
        if "covtype" in env.lower():
            name = "CoverType, " + (
                "changing" if "abrupt" in env or "drift" in env else "stationary"
            )
        methods = ["nb2_original", "v2_marginal", "normalized_mse", "unweighted_mse", "linucb"]
        if any(int(lookup[env, m]["n"]) != 20 for m in methods):
            raise ValueError("Extension seed coverage differs")
        lines.append(
            " & ".join(
                [name]
                + [
                    "$"
                    + number(lookup[env, m]["regret_mean"], 0)
                    + r"\pm"
                    + number(lookup[env, m]["regret_sd"], 0)
                    + "$"
                    for m in methods
                ]
            )
            + r" \\"
        )
        row = comparisons[env, "nb2_original"]
        prob = row["exact_sign_p"] if row["primary"] == "True" else row["holm_secondary_p"]
        effect_lines.append(
            " & ".join(
                [
                    name,
                    number(row["mean_benefit"], 2),
                    number(row["percent_benefit"], 2) + r"\%",
                    "[" + number(row["ci_low"], 2) + ", " + number(row["ci_high"], 2) + "]",
                    row["wins"] + "/" + row["n_pairs"],
                    pvalue(prob),
                ]
            )
            + r" \\"
        )
    write("extension_v4_rows.tex", lines)
    write("extension_v4_effect_rows.tex", effect_lines)
    primary = report["primary"]
    write(
        "extension_v4_primary.tex",
        [
            r"\newcommand{\DirectBenefit}{" + number(primary["mean_benefit"], 2) + "}",
            r"\newcommand{\DirectPercent}{" + number(primary["percent_benefit"], 2) + r"\%}",
            r"\newcommand{\DirectInterval}{["
            + number(primary["ci_low"], 2)
            + ", "
            + number(primary["ci_high"], 2)
            + "]}",
            r"\newcommand{\DirectWins}{"
            + str(primary["wins"])
            + "/"
            + str(primary["n_pairs"])
            + "}",
            r"\newcommand{\DirectP}{" + pvalue(primary["exact_sign_p"]) + "}",
            r"\newcommand{\DirectSupport}{"
            + ("met" if report["primary_supported"] else "did not meet")
            + "}",
        ],
    )
    return report


def optimization():
    audit = read_json("artifacts/optimization_v5_verification.json")
    if audit["status"] != "passed" or audit["confirmation_runs"] != 160:
        raise ValueError("Independent committee-size verification is incomplete")
    register("scripts/optimize_v5_verify.py", audit["verification_script_sha256"])
    register("artifacts/optimization_v5_confirmation_plan.json", audit["plan_sha256"])
    confirmation_plan = read_json("artifacts/optimization_v5_confirmation_plan.json")
    register(
        "artifacts/optimization_v5_development_plan.json",
        confirmation_plan["development_plan_sha256"],
    )
    prefix = "artifacts/optimization_v5_development_analysis"
    register(f"{prefix}/selection.json", confirmation_plan["selection_sha256"])
    bind(read_json(f"{prefix}/integrity.json"), prefix + "/")
    report = read_json(f"{prefix}/review.json")
    if report["n_runs"] != 80:
        raise ValueError("Optimization development is not complete")
    bind({r["path"]: r["sha256"] for r in report["provenance"]})
    selection = read_json(f"{prefix}/selection.json")
    result = {"development": report, "selection": selection, "confirmation": None}
    if selection["eligible"]:
        prefix = "artifacts/optimization_v5_confirmation_analysis"
        register(f"{prefix}/per_seed.csv", audit["per_seed_sha256"])
        register(f"{prefix}/paired_comparisons.csv", audit["comparisons_sha256"])
        bind(read_json(f"{prefix}/integrity.json"), prefix + "/")
        final = read_json(f"{prefix}/review.json")
        if final["n_runs"] != 160:
            raise ValueError("Eligible optimization still requires complete confirmation")
        bind({r["path"]: r["sha256"] for r in final["provenance"]})
        rows = read_csv(f"{prefix}/method_means.csv")
        aggregate = [r for r in rows if r["environment"] == "aggregate"]
        labels = {
            "full15_unweighted": "Full15 UNW",
            "nb2_original_matched": "Matched NB2",
            "three_rates": "Three-rate UNW",
            "linucb": "LinUCB",
        }
        lines = []
        for r in aggregate:
            label = labels.get(r["method"], r["method"].replace("_", " "))
            lines.append(
                " & ".join(
                    [
                        label,
                        r["committee_members"],
                        number(r["trainable_reward_parameters"], 0),
                        number(r["regret_mean"], 2),
                        number(r["elapsed_seconds_mean"], 2),
                    ]
                )
                + r" \\"
            )
        write("optimization_v5_rows.tex", lines)
        result["confirmation"] = final
    return result


def main():
    studies = {"reference": reference(), "extension": extension(), "optimization": optimization()}
    record = {
        "scope": "Publication extraction only; requires complete planned studies",
        "inputs": INPUTS,
        "outputs": OUTPUTS,
        "script_sha256": digest(Path(__file__)),
        "studies": studies,
    }
    (PAPER / "followup_asset_manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "extracted", "input_files": len(INPUTS)}))


if __name__ == "__main__":
    main()

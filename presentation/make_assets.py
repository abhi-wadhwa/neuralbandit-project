"""Build five talk frames only from complete, hash-verified published evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_METHODS = {
    "nb2_original": "NB2",
    "nb3": "NB3",
    "banditron": "Banditron",
    "linucb": "LinUCB",
    "linear_cts": "Linear TS",
}
SYNTHETIC_TASKS = {
    "synthetic_stationary_default": "Stationary, scale 1",
    "synthetic_irregular_default": "Irregular, scale 1",
    "synthetic_stationary_high": "Stationary, scale 4",
    "synthetic_irregular_high": "Irregular, scale 4",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


class Inputs:
    def __init__(self, root):
        self.root = root.resolve()
        self.hashes = {}

    def file(self, name, expected=None):
        relative = PurePosixPath(name)
        require(
            not relative.is_absolute()
            and ".." not in relative.parts
            and "\\" not in name
            and ":" not in name,
            f"Unsafe input path: {name}",
        )
        path = (self.root / name).resolve()
        require(path.is_relative_to(self.root), f"Input escapes source root: {name}")
        require(path.is_file(), f"Required completed evidence is absent: {name}")
        if name not in self.hashes:
            self.hashes[name] = sha(path)
        require(expected is None or self.hashes[name] == expected, f"Input hash mismatch: {name}")
        return path

    def json(self, name):
        return json.loads(self.file(name).read_text(encoding="utf-8"))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.file(name).read_text(encoding="utf-8"))))

    def bind(self, mapping, prefix=""):
        for name, expected in mapping.items():
            self.file(prefix + name, expected)


def complete_inputs(root):
    inputs = Inputs(root)
    manifest = inputs.json("paper/followup_asset_manifest.json")
    inputs.bind(manifest["inputs"])
    inputs.bind(manifest["outputs"])
    inputs.file("paper/make_followup_assets.py", manifest["script_sha256"])

    reference = inputs.json("artifacts/reference_v4_independent_validation.json")
    require(
        reference["status"] == "passed"
        and reference["publication_gate_passed"]
        and reference["completed_runs"] == reference["planned_runs"] == 100
        and reference["checked_checkpoints"] == 100
        and reference["checkpoint_rounds_observed"] == reference["planned_rounds"] == 250000000,
        "Reference study is incomplete",
    )
    inputs.bind(reference["input_sha256"])
    publication = inputs.json("artifacts/reference_v4_publication/manifest.json")
    require(
        publication["status"] == "complete_reference_publication_assets"
        and publication["completed_runs"] == 100
        and publication["rounds"] == 250000000,
        "Reference figure publication gate is incomplete",
    )
    inputs.bind(publication["inputs_sha256"])
    inputs.bind(publication["outputs_sha256"], "artifacts/reference_v4_publication/")
    require(
        publication["analytic_baseline"]["variance_band"] is False,
        "Unexpected analytic uncertainty band",
    )
    reference_rows = inputs.csv("artifacts/reference_v4_analysis/method_means.csv")
    require(manifest["studies"]["reference"]["runs"] == 100, "Paper reference scope differs")
    require(
        manifest["studies"]["reference"]["rows"] == reference_rows, "Paper reference rows differ"
    )

    extension = inputs.json("artifacts/extension_v4_validation.json")
    require(
        extension["status"] == "passed"
        and extension["raw_runs"] == 600
        and extension["paired_comparisons"] == 24
        and extension["secondary_tests"] == 23
        and extension["sign_tests_match"]
        and extension["holm_adjustment_matches"]
        and extension["analysis_inputs_verified"],
        "V4 validation gate is incomplete",
    )
    inputs.file("scripts/evaluate_v4_validate.py", extension["verifier_sha256"])
    inputs.file("artifacts/extension_v4_plan.json", extension["plan_sha256"])
    inputs.bind(extension["analysis_artifacts"], "artifacts/extension_v4_analysis/")
    extension_report = inputs.json("artifacts/extension_v4_analysis/analysis.json")
    require(
        extension_report["n_runs"] == 600 and extension_report["total_rounds"] == 18000000,
        "V4 is incomplete",
    )
    inputs.bind({r["path"]: r["sha256"] for r in extension_report["inputs"]})
    require(manifest["studies"]["extension"] == extension_report, "Paper V4 report differs")

    audit = inputs.json("artifacts/optimization_v5_verification.json")
    require(
        audit["status"] == "passed"
        and audit["confirmation_runs"] == 160
        and audit["comparisons_verified"] == 15
        and audit["secondary_holm_tests"] == 14,
        "V5 validation gate is incomplete",
    )
    inputs.file("scripts/optimize_v5_verify.py", audit["verification_script_sha256"])
    inputs.file("artifacts/optimization_v5_confirmation_plan.json", audit["plan_sha256"])
    prefix = "artifacts/optimization_v5_confirmation_analysis/"
    inputs.file(prefix + "per_seed.csv", audit["per_seed_sha256"])
    inputs.file(prefix + "paired_comparisons.csv", audit["comparisons_sha256"])
    optimization = inputs.json(prefix + "review.json")
    inputs.bind(inputs.json(prefix + "integrity.json"), prefix)
    require(
        optimization["n_runs"] == 160 and optimization["total_rounds"] == 3200000,
        "V5 confirmation is incomplete",
    )
    require(optimization["plan_sha256"] == audit["plan_sha256"], "V5 analysis plan differs")
    inputs.bind({r["path"]: r["sha256"] for r in optimization["provenance"]})
    plan = inputs.json("artifacts/optimization_v5_confirmation_plan.json")
    inputs.file("artifacts/optimization_v5_development_plan.json", plan["development_plan_sha256"])
    development_prefix = "artifacts/optimization_v5_development_analysis/"
    inputs.file(development_prefix + "selection.json", plan["selection_sha256"])
    development = inputs.json(development_prefix + "review.json")
    require(
        development["n_runs"] == 80 and development["total_rounds"] == 800000,
        "V5 development is incomplete",
    )
    inputs.bind(inputs.json(development_prefix + "integrity.json"), development_prefix)
    inputs.bind({r["path"]: r["sha256"] for r in development["provenance"]})
    require(
        manifest["studies"]["optimization"]["confirmation"] == optimization,
        "Paper V5 report differs",
    )
    primary = optimization["primary"]
    supported = primary["mean_benefit"] > 0 and primary["ci_low"] > 0 and primary["sign_p"] < 0.05
    require(
        not supported and optimization["primary_supported"] is False,
        "V5 support conclusion differs from the reported study",
    )

    source = reference["scientific_source_hash"]
    require(
        extension_report["code_hash"]
        == optimization["code_hash"]
        == development["code_hash"]
        == source,
        "Scientific source identities differ",
    )
    # The existing V3 figure is copied from the already reviewed paper assets.
    initial = inputs.json("paper/asset_manifest.json")
    inputs.bind(initial["inputs"])
    inputs.file("paper/make_assets.py", initial["script_sha256"])
    require(initial["scientific_source_hash"] == source, "Initial figure source differs")
    inputs.file("paper/figures/confirmation_curves.pdf")
    return inputs, {
        "reference": reference_rows,
        "extension": inputs.csv("artifacts/extension_v4_analysis/method_means.csv"),
        "extension_report": extension_report,
        "optimization": inputs.csv(prefix + "method_means.csv"),
        "optimization_report": optimization,
    }


def number(value, places=0):
    value = float(value)
    require(math.isfinite(value), "Nonfinite display value")
    return f"{value:,.{places}f}"


def probability(value):
    value = float(value)
    require(math.isfinite(value) and 0 <= value <= 1, "Invalid probability")
    if value >= 0.001:
        return f"{value:.4f}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return mantissa + r"\times10^{" + str(int(exponent)) + "}"


def frames(data):
    reference = {(r["environment"], r["method"]): r for r in data["reference"]}
    require(
        len(data["reference"]) == len(reference) == 10,
        "Reference table must have ten unique groups",
    )
    require(
        set(reference)
        == {(e, m) for e in ("covtype_stationary", "covtype_abrupt") for m in REFERENCE_METHODS},
        "Incomplete reference display matrix",
    )
    ref_rows = []
    for method, label in REFERENCE_METHODS.items():
        stationary = reference["covtype_stationary", method]
        abrupt = reference["covtype_abrupt", method]
        require(
            int(stationary["n_seeds"]) == int(abrupt["n_seeds"]) == 10, "Wrong reference seed count"
        )
        ref_rows.append(
            " & ".join(
                [
                    label,
                    number(100 * float(stationary["source_last_100k_accuracy"])),
                    "$"
                    + number(100 * float(stationary["last_100k_accuracy_mean"]), 2)
                    + r"\pm"
                    + number(100 * float(stationary["last_100k_accuracy_sd"]), 2)
                    + "$",
                    number(stationary["source_difference_percentage_points"], 2),
                    "$"
                    + number(100 * float(abrupt["last_100k_accuracy_mean"]), 2)
                    + r"\pm"
                    + number(100 * float(abrupt["last_100k_accuracy_sd"]), 2)
                    + "$",
                ]
            )
            + r" \\"
        )

    extension = {(r["environment"], r["method"]): r for r in data["extension"]}
    require(
        len(data["extension"]) == len(extension) == 30, "V4 table must have thirty unique groups"
    )
    envs = sorted({key[0] for key in extension})
    require(len(envs) == 6 and set(SYNTHETIC_TASKS).issubset(envs), "V4 needs all six tasks")
    methods = {"nb2_original", "v2_marginal", "normalized_mse", "unweighted_mse", "linucb"}
    require(
        set(extension) == {(e, m) for e in envs for m in methods}, "Missing V4 method/task cells"
    )
    require(all(int(row["n"]) == 20 for row in extension.values()), "Wrong V4 replicate count")
    display_envs = [*SYNTHETIC_TASKS, *[e for e in envs if e not in SYNTHETIC_TASKS]]
    ext_rows = []
    for env in display_envs:
        label = SYNTHETIC_TASKS.get(env)
        if label is None:
            require("covtype" in env, "Unexpected extension task")
            label = "CoverType, " + (
                "changing" if "abrupt" in env or "drift" in env else "stationary"
            )
        ext_rows.append(
            " & ".join(
                [label, "20k" if env in SYNTHETIC_TASKS else "50k"]
                + [
                    number(extension[env, m]["regret_mean"])
                    for m in ("nb2_original", "unweighted_mse", "linucb")
                ]
            )
            + r" \\"
        )
    direct = data["extension_report"]["primary"]
    require(
        direct["environment"] == "synthetic_irregular_default"
        and direct["control"] == "nb2_original",
        "Unexpected V4 primary",
    )
    require(int(direct["n_pairs"]) == 20, "Wrong V4 primary pair count")
    support = "met" if data["extension_report"]["primary_supported"] else "not met"
    adverse = [
        row
        for row in data["extension_report"]["comparisons"]
        if row["environment"] == "covtype_abrupt_extension" and row["control"] == "v2_marginal"
    ]
    require(len(adverse) == 1, "Missing declared CoverType/M-IPS counterexample")
    adverse = adverse[0]
    mips = float(extension["covtype_abrupt_extension", "v2_marginal"]["regret_mean"])
    unw = float(extension["covtype_abrupt_extension", "unweighted_mse"]["regret_mean"])
    require(
        adverse["mean_benefit"] < 0
        and adverse["wins"] == 0
        and adverse["losses"] == 20
        and abs(adverse["mean_benefit"] - (mips - unw)) < 1e-6
        and abs(adverse["percent_benefit"] - 100 * (mips - unw) / mips) < 1e-6,
        "Counterexample direction, denominator, or paired outcome differs",
    )

    optimization = {r["method"]: r for r in data["optimization"] if r["environment"] == "aggregate"}
    labels = {
        "full15_unweighted": "Full UNW",
        "three_rates": "Three-rate UNW",
        "nb2_original_matched": "Matched NB2",
        "linucb": "LinUCB",
    }
    require(set(optimization) == set(labels), "Incomplete V5 aggregate comparison")
    opt_rows = []
    for method, label in labels.items():
        row = optimization[method]
        require(int(row["seed_clusters"]) == 10, "Wrong V5 seed-cluster count")
        opt_rows.append(
            " & ".join(
                [
                    label,
                    row["committee_members"] if method != "linucb" else "--",
                    number(row["trainable_reward_parameters"]) if method != "linucb" else "--",
                    "$" + number(row["regret_mean"]) + r"\pm" + number(row["regret_seed_sd"]) + "$",
                ]
            )
            + r" \\"
        )
    small = optimization["three_rates"]
    full = optimization["full15_unweighted"]
    reduction = 100 * (
        1 - float(small["trainable_reward_parameters"]) / float(full["trainable_reward_parameters"])
    )
    primary = data["optimization_report"]["primary"]
    require(
        data["optimization_report"]["primary_supported"] is False,
        "V5 support rule must be reported as not met",
    )

    def interval(row):
        return "[" + number(row["ci_low"], 2) + ", " + number(row["ci_high"], 2) + "]"

    blocks = [
        r"\begin{frame}{Historical reference: the complete learning curves}",
        r"\centering\includegraphics[width=.99\textwidth,height=.62\textheight,keepaspectratio]{figures/reference_v4_curves.pdf}",
        r"\small 100 runs; ten seeds per method/condition; 2.5 million rounds per run.",
        r"\par Mean $\pm$ one seed SD, not confidence intervals. Dashed uniform-action line: analytic expectation, without a variance band.",
        r"\par\footnotesize Perfect-label mistakes are not the source's unavailable offline-classifier regret. The full horizon is inferred from its figure.",
        r"\end{frame}",
        r"\begin{frame}{Source comparison: final 100,000 predictions}",
        r"\centering\small\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrr}\toprule",
        r" & Source & Stationary & Difference & Changing\\",
        r"Method & (\%) & (\%) & (pp) & (\%)\\\midrule",
        *ref_rows,
        r"\bottomrule\end{tabular}",
        r"\vspace{4mm}\par\small Reproduced accuracy: mean $\pm$ sample SD over ten seeds. Difference is reproduced minus rounded source stationary accuracy.",
        r"\vspace{3mm}\par No numerical source drift accuracy is supplied. Completing the benchmark establishes a reproduction attempt; numerical agreement is assessed by these differences.",
        r"\end{frame}",
        r"\begin{frame}{Direct comparison across all six extension tasks}",
        r"\centering\small\setlength{\tabcolsep}{5pt}\begin{tabular}{lrrrr}\toprule",
        r"Task & Rounds & Matched NB2 & UNW & LinUCB\\\midrule",
        *ext_rows,
        r"\bottomrule\end{tabular}",
        r"\vspace{2mm}\par\small Means over twenty seeds; lower is better. Synthetic: expected pseudo-regret. CoverType: perfect-label mistakes. Compare within rows.",
        r"\vspace{2mm}\par\small\textbf{Changing CoverType counterexample:} M-IPS has "
        + number(mips, 2)
        + " mistakes versus "
        + number(unw, 2)
        + " for UNW. UNW makes "
        + number(-adverse["percent_benefit"], 2)
        + r"\% more mistakes (20/20 paired losses; Holm $p="
        + probability(adverse["holm_secondary_p"])
        + "$).",
        r"\vspace{2mm}\par\footnotesize Study: 600 runs, five methods. M-IPS and N-IPS are fully reported in the paper. NB2 uses matched extension hyperparameters, separate from the historical reference.",
        r"\end{frame}",
        r"\begin{frame}{Direct comparison: the declared primary and its limits}",
        r"\large Default-scale irregular task: matched NB2 minus UNW.",
        r"\vspace{4mm}\par Mean paired benefit: $"
        + number(direct["mean_benefit"], 2)
        + r"$ ("
        + number(direct["percent_benefit"], 2)
        + r"\%).",
        r"\par 95\% paired whole-seed bootstrap interval: $" + interval(direct) + "$.",
        r"\par "
        + str(direct["wins"])
        + r"/20 wins; exact two-sided sign $p="
        + probability(direct["exact_sign_p"])
        + "$.",
        r"\vspace{3mm}\par\textbf{Predeclared support rule: " + support + ".}",
        r"\vspace{3mm}\small\begin{itemize}",
        r"\item Positive mean, positive interval lower bound, and sign $p<.05$ are all required; the sign test addresses a different null from the mean.",
        r"\item Twenty-three secondary sign tests receive Holm adjustment; bootstrap intervals remain unadjusted.",
        r"\item Fixed configurations, one real dataset, and no modern neural confidence/posterior baseline. No universal ranking follows.",
        r"\end{itemize}\end{frame}",
        r"\begin{frame}{A smaller committee: efficiency with an inconclusive primary}",
        r"\centering\small\setlength{\tabcolsep}{5pt}\begin{tabular}{lrrr}\toprule",
        r"Method & Members & Neural weights & Mean regret $\pm$ SD\\\midrule",
        *opt_rows,
        r"\bottomrule\end{tabular}",
        r"\vspace{3mm}\par\small Ten seed clusters; each averages four tasks at 20k rounds. SD is across seed means, not a confidence interval.",
        r"\vspace{2mm}\par\textbf{Predeclared superiority rule: not met.}",
        r"\par Full minus small: $"
        + number(primary["mean_benefit"], 2)
        + r"$; 95\% CI $"
        + interval(primary)
        + "$; "
        + str(primary["wins"])
        + r"/10 wins, sign $p="
        + probability(primary["sign_p"])
        + "$.",
        r"\vspace{2mm}\par "
        + number(reduction, 1)
        + r"\% fewer neural weights; shared-host runtime is descriptive. No superiority over full UNW, equivalence, or noninferiority claim follows.",
        r"\end{frame}",
    ]
    return "\n".join(blocks) + "\n"


def build(root):
    inputs, data = complete_inputs(root)
    text = frames(data)
    target = root / "presentation"
    generated = target / "generated"
    figures = target / "figures"
    generated.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    copied = {}
    for source, destination in {
        "paper/figures/confirmation_curves.pdf": "confirmation_curves.pdf",
        "artifacts/reference_v4_publication/reference_mistake_curves.pdf": "reference_v4_curves.pdf",
    }.items():
        original = inputs.file(source)
        temporary = figures / (destination + ".tmp")
        shutil.copyfile(original, temporary)
        require(sha(temporary) == inputs.hashes[source], f"Figure copy changed: {source}")
        temporary.replace(figures / destination)
        copied["figures/" + destination] = inputs.hashes[source]
    temporary = generated / "new_studies.tex.tmp"
    temporary.write_text(text, encoding="utf-8")
    receipt = {
        "status": "complete_followup_talk_assets",
        "added_frames": 5,
        "source_manifest_sha256": inputs.hashes["paper/followup_asset_manifest.json"],
        "generator_sha256": sha(Path(__file__)),
        "inputs_sha256": inputs.hashes,
        "outputs_sha256": {"generated/new_studies.tex": sha(temporary), **copied},
        "scope": "Typesetting only. All complete studies and nested evidence hashes checked; no learners or statistical choices added.",
    }
    (generated / "asset_manifest.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(generated / "new_studies.tex")
    return {"status": receipt["status"], "added_frames": 5, "inputs_verified": len(inputs.hashes)}


def self_test():
    with tempfile.TemporaryDirectory(prefix="bandit_talk_asset_checks_") as temporary:
        root = Path(temporary)
        try:
            build(root)
        except ValueError as error:
            require("absent" in str(error), "Unexpected missing-gate failure")
        else:
            raise AssertionError("Missing final gate accepted")
        require(
            not (root / "presentation/generated/new_studies.tex").exists(),
            "Incomplete final slide file created",
        )
        file = root / "sample.json"
        file.write_text("{}", encoding="utf-8")
        try:
            Inputs(root).file("sample.json", "0" * 64)
        except ValueError as error:
            require("hash mismatch" in str(error), "Wrong stale-input rejection")
        else:
            raise AssertionError("Stale input accepted")
        try:
            Inputs(root).file("../outside.json")
        except ValueError:
            pass
        else:
            raise AssertionError("Escaping input path accepted")
    # Artificial fixtures exercise formatting only; no partial study is read.
    ref = [
        dict(
            environment=e,
            method=m,
            n_seeds="10",
            source_last_100k_accuracy=".7",
            last_100k_accuracy_mean=".6",
            last_100k_accuracy_sd=".01",
            source_difference_percentage_points="-10",
        )
        for e in ("covtype_stationary", "covtype_abrupt")
        for m in REFERENCE_METHODS
    ]
    envs = [*SYNTHETIC_TASKS, "covtype_stationary_extension", "covtype_abrupt_extension"]
    ext = [
        dict(environment=e, method=m, n="20", regret_mean="100")
        for e in envs
        for m in ("nb2_original", "v2_marginal", "normalized_mse", "unweighted_mse", "linucb")
    ]
    primary = dict(
        environment="synthetic_irregular_default",
        control="nb2_original",
        n_pairs=20,
        mean_benefit=10,
        percent_benefit=10,
        ci_low=1,
        ci_high=20,
        wins=15,
        exact_sign_p=0.02,
    )
    opt = [
        dict(
            environment="aggregate",
            method=m,
            seed_clusters="10",
            committee_members=str(n),
            trainable_reward_parameters=str(w),
            regret_mean="100",
            regret_seed_sd="10",
        )
        for m, n, w in (
            ("full15_unweighted", 15, 79821),
            ("three_rates", 3, 11025),
            ("nb2_original_matched", 15, 79821),
            ("linucb", 0, 147),
        )
    ]
    data = dict(
        reference=ref,
        extension=ext,
        extension_report=dict(
            primary=primary,
            primary_supported=True,
            comparisons=[
                dict(
                    environment="covtype_abrupt_extension",
                    control="v2_marginal",
                    mean_benefit=-10.0,
                    percent_benefit=-10.0,
                    wins=0,
                    losses=20,
                    holm_secondary_p=0.001,
                )
            ],
        ),
        optimization=opt,
        optimization_report=dict(
            primary=dict(mean_benefit=10, ci_low=1, ci_high=20, wins=8, sign_p=0.109375),
            primary_supported=False,
        ),
    )
    next(
        row
        for row in ext
        if row["environment"] == "covtype_abrupt_extension" and row["method"] == "unweighted_mse"
    )["regret_mean"] = "110"
    result = frames(data)
    require(
        result.count(r"\begin{frame}") == result.count(r"\end{frame}") == 5, "Frame count differs"
    )
    require("Predeclared superiority rule: not met" in result, "Negative V5 inference omitted")
    require(
        "not confidence intervals" in result and "perfect-label" in result,
        "Metric/uncertainty labels absent",
    )
    require(
        "Changing CoverType counterexample" in result and "20/20 paired losses" in result,
        "Adverse control comparison omitted",
    )
    data["extension"] = data["extension"][:-1]
    try:
        frames(data)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete display table accepted")
    return {
        "status": "passed",
        "checks": 8,
        "research_inputs_read": False,
        "final_slides_written": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test() if args.self_test else build(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()

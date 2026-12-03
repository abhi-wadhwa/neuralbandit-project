"""Export complete, independently checked follow-up evidence; never partial studies.

Only declared run files are packed. SHA-256 is checked before packing, during
streaming ZIP writes, and by rereading every ZIP member. No learner is executed.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024
RUN_FILES = (
    "summary.json",
    "checkpoint.pt",
    "manifest.json",
    "config.resolved.yaml",
    "metrics.csv",
    "diagnostics.npz",
    "execution_provenance.json",
)
REQUIRED = RUN_FILES[:5]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_relative(name):
    path = PurePosixPath(name)
    require(
        isinstance(name, str)
        and name == path.as_posix()
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and ":" not in name
        and bool(path.parts),
        f"Unsafe/nonrelative evidence path: {name}",
    )
    return path


class Evidence:
    def __init__(self, root):
        self.root = root.resolve()
        self.hashes = {}
        self.files = set()

    def path(self, relative):
        safe_relative(relative)
        path = (self.root / relative).resolve()
        require(path.is_relative_to(self.root), f"Evidence escapes root: {relative}")
        require(path.is_file(), f"Missing evidence: {relative}")
        return path

    def bind(self, relative, expected=None, include=True):
        path = self.path(relative)
        if relative not in self.hashes:
            self.hashes[relative] = digest(path)
        actual = self.hashes[relative]
        require(expected is None or actual == expected, f"Hash mismatch: {relative}")
        if include:
            self.files.add(relative)
        return actual

    def read(self, relative):
        self.bind(relative)
        return json.loads(self.path(relative).read_text(encoding="utf-8-sig"))

    def source(self, expected):
        paths = sorted((self.root / "src").rglob("*.py"))
        paths += [self.root / "pyproject.toml", self.root / "uv.lock"]
        require(len(paths) > 2, "A source checkout/archive is required")
        h = hashlib.sha256()
        for path in paths:
            h.update(path.relative_to(self.root).as_posix().encode())
            h.update(path.read_bytes())
        require(h.hexdigest() == expected, "Frozen scientific source/dependencies changed")

    def artifacts(self, prefix, integrity):
        for name, expected in integrity.items():
            self.bind(prefix + "/" + name, expected)


def complete_matrix(evidence, plan, run_root, expected_count, bound):
    """Require all planned summaries, a completed sweep, and bound raw inputs."""
    records = plan.get("records", plan.get("expected"))
    require(len(records) == expected_count, "Unexpected planned matrix size")
    expected = {r["run_id"]: r for r in records}
    require(len(expected) == expected_count, "Duplicate planned run identity")
    run_path = evidence.root / run_root
    observed = {p.parent.name for p in run_path.glob("*/summary.json")}
    require(observed == set(expected), f"Incomplete/extra run matrix: {run_root}")
    sweep = evidence.read(run_root + "/sweep_manifest.json")
    require(sweep["status"] == "completed" and not sweep.get("errors"), "Incomplete sweep")
    require(sweep["code_hash"] == plan["code_hash"], "Sweep source identity mismatch")
    require(
        len(sweep["expected"]) == expected_count
        and {r["run_id"]: r["config_hash"] for r in sweep["expected"]}
        == {r["run_id"]: r["config_hash"] for r in records},
        "Sweep matrix differs from protocol",
    )
    total = 0
    groups = defaultdict(set)
    for run_id, record in expected.items():
        require(re.fullmatch(r"[0-9a-f]{20}", run_id), "Unsafe run identity")
        prefix = run_root + "/" + run_id + "/"
        summary = evidence.read(prefix + "summary.json")
        horizon = record.get("horizon", plan.get("horizon"))
        require(
            summary["status"] == "completed"
            and summary["completed_rounds"] == summary["horizon"] == horizon,
            f"Incomplete run: {run_id}",
        )
        for key, value in {
            "run_id": run_id,
            "config_hash": record["config_hash"],
            "code_hash": plan["code_hash"],
            "algorithm": record["method"],
            "environment": record["environment"],
            "seed": record["seed"],
        }.items():
            require(summary[key] == value, f"Run {key} mismatch: {run_id}")
        files = set()
        for name in RUN_FILES:
            relative = prefix + name
            if name in REQUIRED or (evidence.root / relative).is_file():
                require(relative in bound, f"Unbound raw evidence: {relative}")
                evidence.bind(relative, bound[relative])
                files.add(relative)
        groups[record["method"], record["environment"]].update(files)
        total += horizon
    require(total == plan["total_rounds"] == sweep["total_rounds"], "Round total mismatch")
    return groups


def followup_analysis(evidence, stage, count):
    plan_name = "artifacts/" + stage + "_plan.json"
    plan = evidence.read(plan_name)
    evidence.source(plan["code_hash"])
    prefix = "artifacts/" + stage + "_analysis"
    integrity = evidence.read(prefix + "/integrity.json")
    evidence.artifacts(prefix, integrity)
    name = "analysis.json" if stage == "extension_v4" else "review.json"
    report = evidence.read(prefix + "/" + name)
    require(report["n_runs"] == count, "Analysis is incomplete")
    require(report["total_rounds"] == plan["total_rounds"], "Analysis round total mismatch")
    require(report["plan_sha256"] == evidence.bind(plan_name), "Stale analysis plan")
    require(report["code_hash"] == plan["code_hash"], "Analysis source mismatch")
    provenance = report["inputs" if stage == "extension_v4" else "provenance"]
    bound = {item["path"]: item["sha256"] for item in provenance}
    require(len(bound) == len(provenance), "Duplicate analysis input path")
    complete_matrix(evidence, plan, "runs/" + stage, count, bound)
    # Verify every recorded input, including any future non-run input.
    for relative, expected in bound.items():
        evidence.bind(relative, expected)
    return plan, prefix


def gate_v5(evidence):
    receipt = evidence.read("artifacts/optimization_v5_verification.json")
    require(
        receipt["status"] == "passed"
        and receipt["independent_of_project_inference_helpers"]
        and receipt["confirmation_runs"] == 160
        and receipt["comparisons_verified"] == 15
        and receipt["secondary_holm_tests"] == 14,
        "V5 independent confirmation receipt is missing/incomplete",
    )
    evidence.bind("scripts/optimize_v5_verify.py", receipt["verification_script_sha256"])
    plans = {}
    for phase, count in [("development", 80), ("confirmation", 160)]:
        stage = "optimization_v5_" + phase
        plan, prefix = followup_analysis(evidence, stage, count)
        plans[phase] = plan
        evidence.bind("scripts/optimize_v5_committee.py", plan["script_sha256"])
        evidence.bind("scripts/analyze_methodology_study.py", plan["helper_sha256"])
        evidence.bind("configs/" + stage + ".yaml", plan["config_sha256"])
    confirmation = plans["confirmation"]
    evidence.bind("artifacts/optimization_v5_confirmation_plan.json", receipt["plan_sha256"])
    evidence.bind(
        "artifacts/optimization_v5_confirmation_analysis/per_seed.csv", receipt["per_seed_sha256"]
    )
    evidence.bind(
        "artifacts/optimization_v5_confirmation_analysis/paired_comparisons.csv",
        receipt["comparisons_sha256"],
    )
    evidence.bind(
        "artifacts/optimization_v5_development_plan.json", confirmation["development_plan_sha256"]
    )
    name = "artifacts/optimization_v5_development_analysis/selection.json"
    evidence.bind(name, confirmation["selection_sha256"])
    selection = evidence.read(name)
    with evidence.path("artifacts/optimization_v5_development_analysis/per_seed.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 80 and len({r["run_id"] for r in rows}) == 80, "Incomplete selection rows")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"], row["environment"]].append(float(row["regret_rate"]))
    scores = {
        method: statistics.mean(
            statistics.mean(values) for (label, _), values in grouped.items() if label == method
        )
        for method in plans["development"]["methods"]
    }
    require(
        all(abs(scores[k] - v) < 1e-12 for k, v in selection["scores"].items()),
        "Selection score mismatch",
    )
    candidate = min(
        (m for m in scores if m != "full15_unweighted"),
        key=lambda m: (scores[m], plans["development"]["neural_parameter_counts"][m], m),
    )
    require(
        selection["eligible"]
        and scores[candidate] < scores["full15_unweighted"]
        and candidate == selection["selected_candidate"] == confirmation["selected_candidate"],
        "Selected candidate does not meet the frozen rule",
    )
    return {"v5-optimization": set(evidence.files)}, 240, 4000000


def gate_extension(evidence):
    receipt = evidence.read("artifacts/extension_v4_validation.json")
    require(
        receipt["status"] == "passed"
        and receipt["raw_runs"] == 600
        and receipt["paired_comparisons"] == 24
        and receipt["secondary_tests"] == 23
        and receipt["sign_tests_match"]
        and receipt["holm_adjustment_matches"]
        and receipt["analysis_inputs_verified"],
        "V4 independent receipt is missing/incomplete",
    )
    evidence.bind("scripts/evaluate_v4_validate.py", receipt["verifier_sha256"])
    plan, prefix = followup_analysis(evidence, "extension_v4", 600)
    evidence.bind("artifacts/extension_v4_plan.json", receipt["plan_sha256"])
    evidence.artifacts(prefix, receipt["analysis_artifacts"])
    for name, expected in plan["configs"].items():
        evidence.bind(name, expected)
    evidence.bind("scripts/evaluate_v4.py", plan["analysis_script_sha256"])
    evidence.bind("scripts/analyze_methodology_study.py", plan["analysis_helper_sha256"])
    return {"v4-extension": set(evidence.files)}, 600, 18000000


def gate_reference(evidence):
    receipt = evidence.read("artifacts/reference_v4_independent_validation.json")
    require(
        receipt["status"] == "passed"
        and receipt["publication_gate_passed"]
        and receipt["planned_runs"]
        == receipt["completed_runs"]
        == receipt["checked_checkpoints"]
        == 100
        and receipt["missing_checkpoint_runs"] == 0
        and receipt["checkpoint_rounds_observed"] == receipt["planned_rounds"] == 250000000
        and bool(receipt["analysis_checks"]),
        "Reference publication gate did not pass; partial reference export is forbidden",
    )
    bound = receipt["input_sha256"]
    for name, expected in bound.items():
        # Dataset and source-paper caches remain separately acquired inputs.
        include = not name.startswith(("data/", "artifacts/sources/"))
        evidence.bind(name, expected, include=include)
    plan = evidence.read("artifacts/reference_v4_plan.json")
    evidence.source(plan["code_hash"])
    require(receipt["scientific_source_hash"] == plan["code_hash"], "Reference source mismatch")
    evidence.bind("configs/reference_v4.yaml", plan["config_sha256"])
    evidence.bind("scripts/reference_v4_study.py", plan["orchestration_script_sha256"])
    amendment = evidence.read("artifacts/reference_v4_execution_amendment.json")
    for name, expected in amendment["bound_files"].items():
        evidence.bind(name, expected)
    prefix = "artifacts/reference_v4_analysis"
    integrity = evidence.read(prefix + "/integrity.json")
    require(
        integrity["status"] == "all_100_reference_runs_completed_and_checked"
        and integrity["runs"] == 100
        and integrity["rounds"] == 250000000,
        "Reference analyzer did not certify the complete matrix",
    )
    require(
        integrity["plan_sha256"] == evidence.bind("artifacts/reference_v4_plan.json"),
        "Stale reference analysis",
    )
    for name, expected in integrity["input_hashes"].items():
        evidence.bind(name, expected)
    # Checker binds summary/checkpoint/manifest/provenance; resolved configs and
    # metrics are ancillary runner outputs, hashed here after the full gate.
    for rec in plan["expected"]:
        for name in ("config.resolved.yaml", "metrics.csv", "diagnostics.npz"):
            relative = "runs/reference_v4/" + rec["run_id"] + "/" + name
            if name != "diagnostics.npz" or (evidence.root / relative).is_file():
                bound[relative] = evidence.bind(relative)
    groups = complete_matrix(evidence, plan, "runs/reference_v4", 100, bound)
    require(len(groups) == 10, "Reference must have ten method/environment shards")
    common = {name for name in evidence.files if not name.startswith("runs/reference_v4/")}
    common.add("runs/reference_v4/sweep_manifest.json")
    return (
        {
            "reference-v4-" + method + "-" + env: files | common
            for (method, env), files in sorted(groups.items())
        },
        100,
        250000000,
    )


def verify_zip(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP member")
        manifest = json.loads(archive.read("EVIDENCE_MANIFEST.json"))
        require(
            set(names) == {"EVIDENCE_MANIFEST.json", *manifest["files"]},
            "ZIP manifest coverage differs",
        )
        for name, record in manifest["files"].items():
            safe_relative(name)
            h = hashlib.sha256()
            size = 0
            with archive.open(name) as stream:
                for chunk in iter(lambda: stream.read(CHUNK), b""):
                    h.update(chunk)
                    size += len(chunk)
            require(
                h.hexdigest() == record["sha256"] and size == record["bytes"],
                f"Corrupt ZIP entry: {name}",
            )
    return manifest


def write_zip(evidence, path, names, study, all_runs, all_rounds):
    files = {
        name: {"sha256": evidence.hashes[name], "bytes": evidence.path(name).stat().st_size}
        for name in sorted(names)
    }
    manifest = {
        "schema_version": 1,
        "study": study,
        "status": "complete_study_gates_passed",
        "complete_study_runs": all_runs,
        "complete_study_rounds": all_rounds,
        "archive_run_ids": sorted(
            {
                PurePosixPath(n).parts[2]
                for n in names
                if n.startswith("runs/") and len(PurePosixPath(n).parts) == 4
            }
        ),
        "exporter_sha256": digest(Path(__file__)),
        "files": files,
        "scope": "Raw evidence plus bound plans/analysis/receipts; use the matching source release. Reference shards must all be extracted together. Source-paper and dataset caches are acquired separately.",
    }
    with zipfile.ZipFile(
        path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for name, record in files.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info._compresslevel = 1
            h = hashlib.sha256()
            size = 0
            with (
                evidence.path(name).open("rb") as source,
                archive.open(info, "w", force_zip64=True) as target,
            ):
                for chunk in iter(lambda: source.read(CHUNK), b""):
                    target.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
            require(
                h.hexdigest() == record["sha256"] and size == record["bytes"],
                f"Input changed during ZIP write: {name}",
            )
        info = zipfile.ZipInfo("EVIDENCE_MANIFEST.json", date_time=(1980, 1, 1, 0, 0, 0))
        archive.writestr(
            info,
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=1,
        )
    require(verify_zip(path) == manifest, "ZIP readback manifest differs")
    return manifest


def export(root, study, output):
    require(not output.exists(), "Output directory must be new; archives are never overwritten")
    evidence = Evidence(root)
    groups, n_runs, n_rounds = {
        "v5": gate_v5,
        "extension": gate_extension,
        "reference": gate_reference,
    }[study](evidence)
    output.mkdir(parents=True)
    archives = []
    for label, names in sorted(groups.items()):
        temporary = output / ("neuralbandit-" + label + "-raw-evidence.zip.part")
        manifest = write_zip(evidence, temporary, names, study, n_runs, n_rounds)
        archives.append(
            {
                "filename": temporary.name.removesuffix(".part"),
                "sha256": digest(temporary),
                "bytes": temporary.stat().st_size,
                "files": len(manifest["files"]),
                "raw_runs": len(manifest["archive_run_ids"]),
            }
        )
    # Final filenames appear only after every shard passed readback.
    for archive in archives:
        (output / (archive["filename"] + ".part")).rename(output / archive["filename"])
    receipt = {
        "status": "passed",
        "study": study,
        "complete_study_runs": n_runs,
        "complete_study_rounds": n_rounds,
        "compression": "ZIP_DEFLATED level 1",
        "streamed_and_readback_sha256_verified": True,
        "archives": archives,
        "exporter_sha256": digest(Path(__file__)),
    }
    (output / "export_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["v5", "extension", "reference", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.study == "verify":
        if args.archive is None:
            parser.error("--archive is required for verify")
        manifest = verify_zip(args.archive)
        print(
            json.dumps(
                {
                    "status": "passed",
                    "archive": str(args.archive),
                    "files": len(manifest["files"]),
                    "sha256": digest(args.archive),
                }
            )
        )
    else:
        if args.output is None:
            parser.error("--output is required")
        print(json.dumps(export(args.root, args.study, args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()

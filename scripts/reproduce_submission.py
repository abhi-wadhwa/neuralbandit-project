"""Portable reproduction entry points; historical plans and analyzers remain unchanged."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def recorded_root(selection):
    entry = next(p for p in selection["selection_input_files"] if p["kind"] == "frozen_plan")
    raw = entry["path"]
    flavor = PureWindowsPath if PureWindowsPath(raw).drive else PurePosixPath
    return str(flavor(raw).parent.parent)


class RootMap:
    """Translate only an explicit historical root, without editing recorded provenance."""

    def __init__(self, old_root, new_root):
        self.flavor = PureWindowsPath if PureWindowsPath(old_root).drive else PurePosixPath
        self.old = self.flavor(old_root)
        self.new = Path(new_root).resolve()

    def relative(self, value):
        path = self.flavor(str(value))
        try:
            relative = path.relative_to(self.old)
        except ValueError as error:
            raise ValueError(
                f"Provenance path is outside declared recorded root: {value}"
            ) from error
        if ".." in relative.parts:
            raise ValueError("Parent traversal in recorded provenance")
        return Path(*relative.parts)

    def archived(self, value):
        result = (self.new / self.relative(value)).resolve()
        if not result.is_relative_to(self.new):
            raise ValueError("Mapped path escapes new root")
        return result

    def __call__(self, value):
        """Path factory only for the frozen analyzer's historical provenance reads."""
        try:
            return self.archived(value)
        except ValueError:
            path = Path(value)
            if path.is_absolute() and path.resolve().is_relative_to(self.new):
                return path
            if (
                not path.is_absolute()
                and not PureWindowsPath(str(value)).is_absolute()
                and not PurePosixPath(str(value)).is_absolute()
            ):
                return path
            raise


def configure(root):
    root = Path(root).resolve()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    return root


def analyzer(root):
    path = root / "scripts/analyze_v3_study.py"
    spec = importlib.util.spec_from_file_location("submission_frozen_v3_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_archive_files(root, mapper):
    selection = read(root / "artifacts/development_v3_analysis/selection.json")
    review = read(root / "artifacts/confirmation_v3_analysis/review.json")
    files = {}
    for item in selection["selection_input_files"] + review["source_files"]:
        path = mapper.archived(item["path"])
        if sha(path) != item["sha256"]:
            raise ValueError(f"Archived evidence hash mismatch: {path}")
        files[path.relative_to(root).as_posix()] = item["sha256"]
    for relative in (
        "artifacts/confirmation_v3_analysis/review.json",
        "artifacts/confirmation_v3_analysis/per_seed.csv",
        "artifacts/confirmation_v3_analysis/method_means.csv",
        "artifacts/confirmation_v3_analysis/paired_comparisons.csv",
        "artifacts/development_v3_analysis/method_means.csv",
        "artifacts/confirmation_v2_analysis/per_seed.csv",
        "artifacts/v3_replay_analysis/all_models.csv",
        "artifacts/v3_replay_budget/metrics.csv",
    ):
        files[relative] = sha(root / relative)
    return files


def export_archive(root, output):
    if output.exists():
        raise FileExistsError("Choose a new evidence archive name")
    selection = read(root / "artifacts/development_v3_analysis/selection.json")
    old = recorded_root(selection)
    files = collect_archive_files(root, RootMap(old, root))
    manifest = dict(
        schema_version=1,
        kind="v3_archived_evidence_for_portable_reanalysis",
        created_at_utc=datetime.now(UTC).isoformat(),
        recorded_root=old,
        scientific_source_hash=selection["code_hash"],
        files=files,
        scope="Recorded original evidence; no regenerated or modified scientific files",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sorted(files):
            archive.write(root / name, name)
        archive.writestr("evidence_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return dict(
        output=str(output), files=len(files), bytes=output.stat().st_size, sha256=sha(output)
    )


def compare_tables(actual, expected, tolerance=1e-8):
    """Compare scientific columns; paths and wall-clock measurements are not invariants."""
    with Path(actual).open(newline="", encoding="utf-8") as stream:
        a = list(csv.DictReader(stream))
    with Path(expected).open(newline="", encoding="utf-8") as stream:
        b = list(csv.DictReader(stream))
    if not a or len(a) != len(b) or set(a[0]) != set(b[0]):
        raise ValueError("Scientific result table schema/row count changed")
    ignored = {key for key in a[0] if key.startswith(("elapsed_seconds", "rounds_per_second"))}
    maximum = 0.0
    for left, right in zip(a, b, strict=True):
        for key in left.keys() - ignored:
            if left[key] == right[key]:
                continue
            try:
                xs = [float(value) for value in left[key].split(";")]
                ys = [float(value) for value in right[key].split(";")]
            except ValueError as error:
                raise ValueError(f"Scientific categorical field changed: {key}") from error
            import math

            for x, y in zip(xs, ys, strict=True):
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError(f"Nonfinite comparison in {key}")
                maximum = max(maximum, abs(x - y))
                if not math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance):
                    raise ValueError(f"Scientific result differs: {key}: {x} versus {y}")
    return dict(rows=len(a), maximum_absolute_numeric_difference=maximum, tolerance=tolerance)


def archived_analysis(root, output, old_root=None):
    if output.exists():
        raise FileExistsError("Choose a new reanalysis output directory")
    selection_path = root / "artifacts/development_v3_analysis/selection.json"
    selection = read(selection_path)
    mapper = RootMap(old_root or recorded_root(selection), root)
    files = collect_archive_files(root, mapper)
    module = analyzer(root)
    # No source or frozen-record bytes change. Only the analyzer-local Path factory
    # maps historical filenames; all existing content/configuration checks still run.
    module.Path = mapper
    result = module.analyze(
        [root / "runs/confirmation_v3"],
        output,
        "final",
        "v2_marginal",
        root / "artifacts/v3_confirmation_plan.json",
        root / "artifacts/v3_source_snapshot",
        selection_path=selection_path,
    )
    comparisons = {
        name: compare_tables(output / name, root / "artifacts/confirmation_v3_analysis" / name)
        for name in ("per_seed.csv", "method_means.csv", "paired_comparisons.csv")
    }
    receipt = dict(
        kind="reanalysis_of_archived_original_evidence_not_new_confirmation",
        created_at_utc=datetime.now(UTC).isoformat(),
        recorded_root=str(mapper.old),
        mapped_root=str(root),
        archived_files_verified=len(files),
        original_plan_sha256=sha(root / "artifacts/v3_confirmation_plan.json"),
        unchanged_selection_sha256=sha(selection_path),
        source_hash=result["source_hash"],
        wrapper_sha256=sha(Path(__file__)),
        comparisons=comparisons,
    )
    write(output / "portable_reanalysis.json", receipt)
    return receipt


def sweep(root, config, output, jobs):
    paths = [str(root / "src")]
    if os.environ.get("NEURALBANDIT_AUDIT_SITE"):
        paths.append(os.environ["NEURALBANDIT_AUDIT_SITE"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "neuralbandit.cli",
            "sweep",
            "--config",
            str(config),
            "--output",
            str(output),
            "--jobs",
            str(jobs),
            "--resume",
        ],
        cwd=root,
        env=env,
        check=True,
    )


def reproduction_plan(original, selection_path, started_at, snapshot):
    plan = dict(original)
    plan["original_declared_at_utc"] = plan.pop("declared_at_utc", None)
    plan.update(
        status="reproduction_of_completed_study_not_new_confirmation",
        reproduction_started_at_utc=started_at,
        selection_sha256=sha(selection_path),
        source_snapshot=str(snapshot),
    )
    return plan


def fresh(root, output, jobs, smoke=False):
    if output.exists():
        raise FileExistsError("Choose a new reproduction output directory")
    output.mkdir(parents=True)
    receipt = dict(
        schema_version=1,
        kind="fresh_reproduction_not_new_confirmatory_evidence",
        started_at_utc=datetime.now(UTC).isoformat(),
        root=str(root),
        jobs=jobs,
        scope="compact smoke only" if smoke else "full declared v3 development and confirmation",
        wrapper_sha256=sha(Path(__file__)),
        status="running",
    )
    write(output / "reproduction.json", receipt)
    if smoke:
        sweep(root, root / "configs/smoke.yaml", output / "runs", jobs)
        from neuralbandit.analysis import generate_report, verify_report

        generate_report([output / "runs"], output / "report")
        check = verify_report(output / "report")
        if not check.get("valid"):
            raise ValueError("Compact reproduction report failed integrity checks")
        receipt.update(status="completed", report_verified=True)
    else:
        module = analyzer(root)
        snapshot = root / "artifacts/v3_source_snapshot"
        sweep(root, root / "configs/development_v3.yaml", output / "development_runs", jobs)
        dev = module.analyze(
            [output / "development_runs"],
            output / "development_analysis",
            "development",
            "v2_marginal",
            root / "artifacts/v3_development_plan.json",
            snapshot,
        )
        selection_path = output / "development_analysis/selection.json"
        if dev["selection"]["candidate"] != "unweighted_mse":
            raise ValueError(
                "Reproduction selected a different candidate; do not relabel it confirmation"
            )
        plan = reproduction_plan(
            read(root / "artifacts/v3_confirmation_plan.json"),
            selection_path,
            receipt["started_at_utc"],
            snapshot,
        )
        plan["original_plan_sha256"] = sha(root / "artifacts/v3_confirmation_plan.json")
        plan_path = output / "confirmation_reproduction_plan.json"
        write(plan_path, plan)
        sweep(root, root / "configs/confirmation_v3.yaml", output / "confirmation_runs", jobs)
        module.analyze(
            [output / "confirmation_runs"],
            output / "confirmation_analysis",
            "final",
            "v2_marginal",
            plan_path,
            snapshot,
            selection_path=selection_path,
        )
        comparisons = {
            name: compare_tables(
                output / "confirmation_analysis" / name,
                root / "artifacts/confirmation_v3_analysis" / name,
            )
            for name in ("per_seed.csv", "method_means.csv", "paired_comparisons.csv")
        }
        receipt.update(
            status="completed",
            comparisons=comparisons,
            reproduced_selection_sha256=sha(selection_path),
        )
    receipt["completed_at_utc"] = datetime.now(UTC).isoformat()
    write(output / "reproduction.json", receipt)
    return receipt


def prepare_oracle(root, output):
    if output.exists():
        raise FileExistsError("Choose a new isolated historical-oracle directory")
    historical = root / "artifacts/v3_environment_diagnostics_mse"
    plan = read(historical / "plan.json")
    snapshot = root / "artifacts/v3_source_snapshot"
    if sha(historical / "committee_at_execution.py") != plan["committee_hash"]:
        raise ValueError("Historical committee hash mismatch")
    if sha(root / "scripts/v3_environment_diagnostics.py") != plan["script_hash"]:
        raise ValueError("Historical diagnostic script hash mismatch")
    shutil.copytree(snapshot, output)
    shutil.copy2(
        historical / "committee_at_execution.py", output / "src/neuralbandit/agents/committee.py"
    )
    (output / "scripts").mkdir(exist_ok=True)
    shutil.copy2(
        root / "scripts/v3_environment_diagnostics.py",
        output / "scripts/v3_environment_diagnostics.py",
    )
    if sha(output / "src/neuralbandit/environments/synthetic.py") != plan["source_hash"]:
        raise ValueError("Historical environment hash mismatch")
    receipt = dict(
        kind="archive_only_historical_oracle_preparation_not_an_executed_fit",
        historical_committee_sha256=plan["committee_hash"],
        script_sha256=plan["script_hash"],
        environment_sha256=plan["source_hash"],
        expected_versions=plan["versions"],
        pyproject_sha256=sha(output / "pyproject.toml"),
        lock_sha256=sha(output / "uv.lock"),
    )
    write(output / "historical_preparation.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["export-archive", "archived", "fresh", "smoke", "prepare-oracle"]
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recorded-root")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = configure(args.root)
    output = args.output.resolve()
    if args.command == "export-archive":
        result = export_archive(root, output)
    elif args.command == "archived":
        result = archived_analysis(root, output, args.recorded_root)
    elif args.command == "prepare-oracle":
        result = prepare_oracle(root, output)
    else:
        result = fresh(root, output, args.jobs, smoke=args.command == "smoke")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

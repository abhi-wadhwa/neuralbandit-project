"""Demonstrate the studied update rules in short, explicitly non-scientific runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_demo(output):
    integrity = json.loads((output / "report/integrity.json").read_text())
    if integrity["runs"] != 6 or integrity["rounds"] != 6000:
        raise ValueError("Incomplete demonstration report")
    for prefix, mapping in [(output, integrity["files"]), (ROOT, integrity["source_inputs"])]:
        for relative, expected in mapping.items():
            if digest(prefix / relative) != expected:
                raise ValueError("Changed demonstration evidence: " + relative)


def descriptive_report(output):
    # The frozen generic v1 reporter identifies originals by selector type;
    # this separate demo preview validates the runs without using that inference.
    from neuralbandit.analysis.aggregate import discover_runs

    records, warnings, provenance = discover_runs([output / "runs"])
    if warnings or len(records) != 6:
        raise ValueError("The six-run demonstration is incomplete")
    report = output / "report"
    report.mkdir()
    files = {Path(p["path"]): p["sha256"] for p in provenance}
    rows = []
    for rec in sorted(records, key=lambda r: (r.summary["algorithm"], r.summary["seed"])):
        summary = rec.summary
        for name in ["manifest.json", "config.resolved.yaml", "trace.csv"]:
            files[rec.path / name] = digest(rec.path / name)
        with (rec.path / "trace.csv").open(newline="") as stream:
            trace = list(csv.DictReader(stream))
        if len(trace) != 1000 or [int(r["round"]) for r in trace] != list(range(1, 1001)):
            raise ValueError("Incomplete or reordered demo trace")
        for row in trace:
            propensity = float(row["action_propensity"])
            weight_propensity = float(row["network_update_propensity"])
            expected = propensity if summary["algorithm"] == "matched_nb2" else 1.0
            if (
                not 0 < propensity <= 1
                or weight_propensity != expected
                or float(row["network_update_scale"]) != 1.0
                or float(row["reward"]) not in (0.0, 1.0)
                or not math.isfinite(float(row["regret"]))
            ):
                raise ValueError("Invalid selected-feedback or update-weight trace")
        for trace_key, summary_key in [
            ("reward", "cumulative_reward"),
            ("regret", "cumulative_regret"),
        ]:
            if not math.isclose(
                sum(float(r[trace_key]) for r in trace),
                summary[summary_key],
                abs_tol=1e-8,
                rel_tol=1e-10,
            ):
                raise ValueError("Demo trace differs from its summary")
        rows.append(
            {
                k: summary[k]
                for k in [
                    "algorithm",
                    "seed",
                    "horizon",
                    "cumulative_reward",
                    "cumulative_regret",
                    "run_id",
                ]
            }
        )
    with (report / "per_seed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Contribution software demonstration",
        "",
        "Six short stationary runs exercise the actual update rules. These two demo seeds do not support inference, a method ranking, or a drift claim.",
        "",
        "| Method | Seed | Rounds | Observed reward | Evaluator-only pseudo-regret | Trace |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['algorithm']} | {row['seed']} | {row['horizon']} | {row['cumulative_reward']:.0f} | {row['cumulative_regret']:.2f} | [CSV](../runs/{row['run_id']}/trace.csv) |"
        )
    lines += [
        "",
        "Learners receive context and chosen-action reward. The trace's regret column is recorded by the evaluator and never passed to the learner.",
        "",
        "The trace checks require scale / update propensity = 1 for UNW and 1 / conditional action propensity for matched NB2. Research conclusions come from the separate completed study cohorts.",
        "",
    ]
    (report / "results.md").write_text("\n".join(lines), encoding="utf-8")
    for name in ["results.md", "per_seed.csv"]:
        files[report / name] = digest(report / name)
    integrity = {
        "scope": "Descriptive software preview, not scientific inference",
        "runs": 6,
        "rounds": 6000,
        "files": {p.relative_to(output).as_posix(): value for p, value in files.items()},
        "source_inputs": {
            name: digest(ROOT / name)
            for name in ["presentation/demo.py", "presentation/demo_config.yaml"]
        },
    }
    (report / "integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    verify_demo(output)


def contribution_demo(output, env):
    output.mkdir(parents=True)
    config = ROOT / "presentation/demo_config.yaml"
    receipt = {
        "kind": "presentation_software_demonstration_not_research_evidence",
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Six stationary 1000-round demonstrations; no inferential conclusions",
    }

    def record():
        (output / "reproduction.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )

    record()
    commands = [["run", "--config", str(config), "--output", str(output / "runs"), "--jobs", "1"]]
    try:
        for arguments in commands:
            log = output / (arguments[0] + ".log")
            with log.open("wb") as stream:
                subprocess.run(
                    [sys.executable, "-m", "neuralbandit.cli", *arguments],
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print(arguments[0] + ": completed")
        manifest = json.loads((output / "runs/sweep_manifest.json").read_text())
        identities = {(r["algorithm"], r["seed"]) for r in manifest["expected"]}
        expected = {
            (method, seed)
            for method in ["matched_nb2", "full15_unweighted", "three_rate_unweighted"]
            for seed in [0, 1]
        }
        if (
            manifest["status"] != "completed"
            or len(manifest["expected"]) != 6
            or manifest["total_rounds"] != 6000
            or identities != expected
        ):
            raise ValueError("The complete six-run demo matrix was not produced")
        os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        descriptive_report(output)
        print("Descriptive preview and integrity checks: completed")
        example = next(
            r
            for r in manifest["expected"]
            if r["algorithm"] == "full15_unweighted" and r["seed"] == 0
        )
        receipt.update(
            status="completed",
            report_verified=True,
            completed_runs=6,
            total_rounds=6000,
            code_hash=manifest["code_hash"],
            trace_example="runs/" + example["run_id"] + "/trace.csv",
            completed_at_utc=datetime.now(UTC).isoformat(),
        )
    except BaseException as error:
        receipt.update(status="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        record()
    print("Selected-feedback trace:", output / receipt["trace_example"])
    print("Report:", output / "report/results.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verify", type=Path, help="Verify an existing six-run demo without running learners"
    )
    parser.add_argument(
        "--portable-smoke",
        action="store_true",
        help="Run the earlier four-run portability smoke instead",
    )
    args = parser.parse_args()
    if args.verify:
        verify_demo(args.verify.resolve())
        print("Demonstration integrity checks passed")
        return
    output = args.output or ROOT / "runs" / (
        "presentation_demo_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    if output.exists():
        raise FileExistsError("Choose a fresh demo output directory")
    output = output.resolve()
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.portable_smoke:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/reproduce_submission.py"),
                "smoke",
                "--output",
                str(output),
                "--jobs",
                "1",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    else:
        contribution_demo(output, env)
    print("Demo output:", output.resolve())
    print("This software demonstration is not an additional research result.")


if __name__ == "__main__":
    main()

"""Portable staged orchestration, with checked subprocess exit codes.

Examples:
  .venv/Scripts/python.exe scripts/run_study.py --stage pilot --jobs 2
  .venv/Scripts/python.exe scripts/run_study.py --stage pipeline --jobs 2
  .venv/Scripts/python.exe scripts/run_study.py --stage full --jobs 2
The full stage executes the actual declared tuning/evaluation/ablation/reference grids.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["smoke", "pilot", "pipeline", "full"], required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/study"))
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def call(*arguments):
        command = [sys.executable, "-m", "neuralbandit.cli", *map(str, arguments)]
        print("RUN:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=environment, check=True)

    def sweep(config, folder, selection=None):
        arguments = [
            "sweep",
            "--config",
            ROOT / "configs" / config,
            "--output",
            output / folder,
            "--jobs",
            args.jobs,
            "--resume",
        ]
        if selection:
            arguments += ["--selection", selection]
        call(*arguments)

    def report(arguments, folder):
        destination = output / folder
        if not (destination / "report.json").exists():
            call("report", *arguments, "--output", destination)
        call("verify", "--report", destination)

    if args.stage == "smoke":
        sweep("smoke.yaml", "smoke")
        report(["--evaluation", output / "smoke"], "smoke_report")
        return
    if args.stage == "pilot":
        sweep("pilot.yaml", "pilot")
        call("data", "prepare", "--dataset", "covtype", "--output", ROOT / "data" / "covtype")
        sweep("covtype_pilot.yaml", "covtype_pilot")
        report(
            ["--evaluation", output / "pilot", "--evaluation", output / "covtype_pilot"],
            "pilot_report",
        )
        call(
            "preflight",
            "--config",
            ROOT / "configs/evaluation.yaml",
            "--profile",
            output / "pilot",
            "--jobs",
            args.jobs,
        )
        return
    pipeline = args.stage == "pipeline"
    tuning = "pipeline_tune.yaml" if pipeline else "tune.yaml"
    evaluation = "pipeline_evaluation.yaml" if pipeline else "evaluation.yaml"
    prefix = "pipeline" if pipeline else "full"
    sweep(tuning, prefix + "_tuning")
    selection = output / (prefix + "_selection.json")
    if not selection.exists():
        call("freeze", "--input", output / (prefix + "_tuning"), "--output", selection)
    if not pipeline:
        call("data", "prepare", "--dataset", "covtype", "--output", ROOT / "data" / "covtype")
    sweep(evaluation, prefix + "_evaluation", selection)
    arguments = ["--evaluation", output / (prefix + "_evaluation")]
    if not pipeline:
        sweep("ablations.yaml", "full_ablations", selection)
        sweep("reference.yaml", "full_reference")
        arguments += [
            "--ablations",
            output / "full_ablations",
            "--reference",
            output / "full_reference",
        ]
    report(arguments, prefix + "_report")


if __name__ == "__main__":
    main()

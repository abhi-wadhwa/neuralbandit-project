"""Exercise a relocated checkout with original project I/O denied by Python audit hooks.

This is a Python-process isolation check, not an operating-system sandbox.
Only the original .venv may be read, for the already installed interpreter/dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from reproduce_submission import sha, write

GUARD = """import os, sys
from pathlib import Path
blocked = Path(os.environ["NEURALBANDIT_DENY_ROOT"]).resolve()
allowed = blocked / ".venv"
def check(event, args):
    if event not in {"open", "os.listdir", "os.scandir"} or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if path.is_relative_to(blocked) and not path.is_relative_to(allowed):
        raise PermissionError("Original project is inaccessible: " + str(path))
sys.addaudithook(check)
sys.path[:] = [p for p in sys.path if not (Path(p or os.getcwd()).resolve().is_relative_to(blocked) and not Path(p or os.getcwd()).resolve().is_relative_to(allowed))]
"""


def check(root, output, evidence_archive=None):
    if output.exists():
        raise FileExistsError("Choose a new validation record")
    stage = Path(tempfile.mkdtemp(prefix="neuralbandit-portability-"))
    for directory in ("src", "configs"):
        shutil.copytree(root / directory, stage / directory)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(root / name, stage / name)
    for relative in (
        "scripts/reproduce_submission.py",
        "scripts/analyze_v3_study.py",
        "scripts/analyze_methodology_study.py",
        "scripts/v3_environment_diagnostics.py",
        "docs/v3_analysis_protocol.md",
        "paper/make_assets.py",
    ):
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    guard = stage / "audit_site"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(GUARD, encoding="utf-8")
    env = dict(
        os.environ,
        NEURALBANDIT_DENY_ROOT=str(root),
        NEURALBANDIT_AUDIT_SITE=str(guard),
        PYTHONPATH=os.pathsep.join([str(guard), str(stage / "src"), str(stage / "scripts")]),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    logs = {}

    def run(name, args):
        result = subprocess.run(
            [sys.executable, *args], cwd=stage, env=env, capture_output=True, text=True
        )
        (stage / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        logs[name] = dict(exit_code=result.returncode, log=str(stage / f"{name}.log"))
        if result.returncode:
            raise RuntimeError(f"{name} failed: {result.stderr[-3000:]}")

    # Positive control: prove that both direct and child-process reads of the
    # original project are actually denied, while its Python environment remains usable.
    probe = "import os,pathlib,subprocess,sys; p=pathlib.Path(os.environ['NEURALBANDIT_DENY_ROOT'])/'pyproject.toml';\ntry: p.read_bytes()\nexcept PermissionError: print('guard active')\nelse: raise RuntimeError('guard missing')"
    run("guard_probe", ["-c", probe])
    run(
        "child_guard_probe",
        [
            "-c",
            "import subprocess,sys; subprocess.run([sys.executable,'-c',"
            + repr(probe)
            + "],check=True)",
        ],
    )
    run("smoke", ["scripts/reproduce_submission.py", "smoke", "--output", "reproduced_smoke"])
    receipt = dict(
        status="passed",
        isolation="Python audit hook denies original project open/listdir/scandir; .venv exception only",
        original_root=str(root),
        relocated_root=str(stage),
        smoke=read_json(stage / "reproduced_smoke/reproduction.json"),
        fresh_full_360_run_matrix_executed=False,
    )
    if evidence_archive:
        with zipfile.ZipFile(evidence_archive) as archive:
            for info in archive.infolist():
                target = (stage / info.filename).resolve()
                if not target.is_relative_to(stage):
                    raise ValueError("Unsafe archive path")
            archive.extractall(stage)
        run(
            "archived",
            ["scripts/reproduce_submission.py", "archived", "--output", "reanalysed_final"],
        )
        run("assets", ["paper/make_assets.py", "--output-paper", "publication_assets"])
        run(
            "assets_override",
            [
                "paper/make_assets.py",
                "--confirmation-analysis",
                "reanalysed_final",
                "--development-analysis",
                "artifacts/development_v3_analysis",
                "--run-root",
                "runs/confirmation_v3",
                "--output-paper",
                "publication_assets_override",
            ],
        )
        same = {}
        for relative in [
            *sorted((root / "paper/generated").glob("*_rows.tex")),
            root / "paper/generated/curve_data.csv",
        ]:
            reproduced = stage / "publication_assets/generated" / relative.name
            same[relative.name] = sha(reproduced) == sha(relative)
            same["override/" + relative.name] = sha(
                stage / "publication_assets_override/generated" / relative.name
            ) == sha(relative)
        if not all(same.values()):
            raise ValueError(f"Publication numerical assets differ: {same}")
        receipt.update(
            evidence_archive_sha256=sha(evidence_archive),
            archived=read_json(stage / "reanalysed_final/portable_reanalysis.json"),
            numerical_publication_assets_byte_identical=same,
        )
    receipt["commands"] = logs
    write(output, receipt)
    print(
        json.dumps(
            {"status": "passed", "record": str(output), "relocated_root": str(stage)}, indent=2
        )
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-archive", type=Path)
    args = parser.parse_args()
    check(args.root.resolve(), args.output.resolve(), args.evidence_archive)

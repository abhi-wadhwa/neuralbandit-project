"""Build the named course documents without changing frozen scientific evidence.

Requires TeX Live/MacTeX (latexmk, XeLaTeX, acmart, Beamer) and Poppler.
Uses only the Python standard library; no experiment environment is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    ("paper", "main", "paper.pdf", (6, 8)),
    ("paper", "supplement", "supplement.pdf", (1, 30)),
    ("presentation", "main", "presentation.pdf", (16, 16)),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def call(arguments, **kwargs):
    return subprocess.run(arguments, check=True, capture_output=True, text=True, **kwargs).stdout


def check_pdf(path, bounds):
    info = call(["pdfinfo", str(path)])
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
    if not bounds[0] <= pages <= bounds[1]:
        raise ValueError(f"{path.name}: {pages} pages outside {bounds}")
    text = call(["pdftotext", "-layout", str(path), "-"])
    for phrase in ("TBD", "still executing", "protocols in progress", "\ufffd"):
        if phrase in text:
            raise ValueError(f"{path.name}: unresolved text {phrase!r}")
    if "Abhi Wadhwa" not in text or re.search(r"\[\?\]|\(\?\?\)", text):
        raise ValueError(f"{path.name}: missing author or unresolved reference")
    fonts = call(["pdffonts", str(path)])
    rows = fonts.splitlines()[2:]
    if not rows:
        raise ValueError(f"{path.name}: missing fonts")
    for row in rows:
        match = re.search(r"\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$", row)
        if not match or match[1] != "yes":
            raise ValueError(f"{path.name}: font embedding check failed: {row}")
    return {
        "pages": pages,
        "sha256": digest(path),
        "fonts_embedded": True,
        "author_present": True,
        "unfinished_text_and_unresolved_references_absent": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for executable in ("latexmk", "xelatex", "pdfinfo", "pdftotext", "pdffonts"):
        if not shutil.which(executable):
            raise SystemExit(f"Install {executable} (TeX Live/MacTeX and Poppler required)")
    env = os.environ.copy()
    env.update(SOURCE_DATE_EPOCH="1796688000", FORCE_SOURCE_DATE="1", TZ="UTC")
    report = {
        "status": "passed",
        "scope": "Typesetting and PDF structure only; no training or scientific reanalysis",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "build_script_sha256": digest(__file__),
        "documents": {},
    }
    for folder, stem, name, bounds in DOCUMENTS:
        print(f"Building {folder}/{stem}.tex", flush=True)
        work = ROOT / folder
        call(
            [
                "latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error",
                "-file-line-error", "-outdir=build/final", f"{stem}.tex",
            ],
            cwd=work, env=env,
        )
        log = (work / "build/final" / f"{stem}.log").read_text(errors="replace")
        bad = re.findall(
            r"(?mi)^.*(?:Overfull \\[hv]box|Missing character|undefined references|"
            r"Citation .* undefined|Reference .* undefined|^! ).*$", log,
        )
        if bad:
            raise ValueError(f"{name}: typesetting issues: {bad}")
        target = output / name
        shutil.copyfile(work / "build/final" / f"{stem}.pdf", target)
        report["documents"][name] = check_pdf(target, bounds)

    sources = set()
    for folder in ("paper", "presentation"):
        base = ROOT / folder
        sources.update(base.glob("*.tex"))
        sources.update(base.glob("*.bib"))
        for sub in ("sections", "supplement_sections", "generated", "figures"):
            sources.update(
                p for p in (base / sub).rglob("*")
                if p.is_file() and p.suffix in {".tex", ".pdf", ".png"}
            )
    sources.update(ROOT / "presentation" / name for name in ("SPEAKER_NOTES.md", "DEMO_BACKUP.md"))
    report["source_inputs_sha256"] = {
        p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)
    }
    archive = output / "latex-source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(sources):
            stream.write(path, path.relative_to(ROOT))
        stream.writestr(
            "README.txt",
            "Named course paper, supplement, and presentation. No training required.\n"
            "Install TeX Live/MacTeX with acmart and Beamer, XeLaTeX and latexmk.\n"
            "From this archive's root, run:\n"
            "latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error paper/main.tex\n"
            "latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error paper/supplement.tex\n"
            "latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error presentation/main.tex\n"
            "The live demo additionally requires the full GitHub project.\n",
        )
    report["latex_archive_sha256"] = digest(archive)
    receipt = output / "build_validation.json"
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    assets = [output / item[2] for item in DOCUMENTS] + [archive, receipt]
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in assets)
    )
    print(json.dumps(report["documents"], indent=2))


if __name__ == "__main__":
    main()

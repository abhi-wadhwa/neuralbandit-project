"""Check final paper/talk PDF structure and render every page for visual review."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def inspect(path, output, page_range=None):
    document = pymupdf.open(path)
    if page_range and not page_range[0] <= len(document) <= page_range[1]:
        raise ValueError(f"{path.name}: expected {page_range}, found {len(document)} pages")
    output.mkdir(parents=True, exist_ok=True)
    pages, fonts = [], {}
    for number, page in enumerate(document, 1):
        text = page.get_text()
        outside = [
            word[4]
            for word in page.get_text("words")
            if word[0] < -0.5
            or word[1] < -0.5
            or word[2] > page.rect.width + 0.5
            or word[3] > page.rect.height + 0.5
        ]
        if "\ufffd" in text or outside:
            raise ValueError(f"{path.name} page {number}: missing glyph or clipped text {outside}")
        for font in page.get_fonts(full=True):
            xref, _, kind, name = font[:4]
            if xref in fonts:
                continue
            program = document.extract_font(xref)[3]
            embedded = bool(program)
            if kind == "Type3":
                embedded = document.xref_get_key(xref, "CharProcs")[0] in {"dict", "xref"}
            fonts[xref] = dict(name=name, kind=kind, embedded=embedded)
            if not embedded:
                raise ValueError(f"{path.name}: unembedded font {name}")
        page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).save(output / f"page-{number}.png")
        (output / f"page-{number}.txt").write_text(text, encoding="utf-8")
        pages.append(dict(page=number, words=len(text.split()), size_points=list(page.rect)[2:]))
    combined = "\n".join(page.get_text() for page in document)
    pending = [
        phrase
        for phrase in ["still executing", "still being evaluated", "protocols in progress", "TBD"]
        if phrase in combined
    ]
    if pending:
        raise ValueError(f"{path.name}: unfinished-result text: {pending}")
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pages": pages,
        "fonts": list(fonts.values()),
        "rendered_directory": output.relative_to(ROOT).as_posix(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "paper/validation_v5.json")
    args = parser.parse_args()
    reports = {}
    for label, relative, bounds in [
        ("paper", "paper/neuralbandit_submission_draft.pdf", (6, 8)),
        ("supplement", "paper/neuralbandit_supplement.pdf", None),
        ("presentation", "presentation/neuralbandit_presentation.pdf", None),
    ]:
        render = ROOT / ("paper/rendered" if label != "presentation" else "presentation/rendered")
        reports[label] = inspect(ROOT / relative, render / label, bounds)
    log_checks = {}
    for relative in [
        "paper/build/main.log",
        "paper/build/supplement.log",
        "presentation/build/main.log",
    ]:
        path = ROOT / relative
        content = path.read_text(encoding="utf-8", errors="replace")
        bad = re.findall(
            r"(?mi)^.*(?:Overfull \\[hv]box|Missing character|undefined references|"
            r"Citation .+ undefined|Reference .+ undefined).*$",
            content,
        )
        if bad:
            raise ValueError(f"{relative}: unresolved typesetting diagnostics {bad}")
        log_checks[relative] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "structural_checks": "passed",
        "visual_review": "required_after_rendering",
        "renderer": "PyMuPDF " + pymupdf.__version__,
        "documents": reports,
        "logs": log_checks,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: len(info["pages"]) for name, info in reports.items()}))


if __name__ == "__main__":
    main()

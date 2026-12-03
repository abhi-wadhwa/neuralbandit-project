"""Render every compiled page and record text/page checks for manuscript review."""

import argparse
import json
from pathlib import Path

import pymupdf

parser = argparse.ArgumentParser()
parser.add_argument("pdf", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open(args.pdf)
records = []
for number, page in enumerate(doc, 1):
    page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).save(args.output / f"page-{number}.png")
    text = page.get_text()
    (args.output / f"page-{number}.txt").write_text(text, encoding="utf-8")
    records.append(
        {
            "page": number,
            "words": len(text.split()),
            "size_points": [page.rect.width, page.rect.height],
            "replacement_characters": text.count("\ufffd"),
            "text_outside_page": [
                word[4]
                for word in page.get_text("words")
                if word[0] < 0
                or word[1] < 0
                or word[2] > page.rect.width
                or word[3] > page.rect.height
            ],
        }
    )
(args.output / "page_checks.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
print(json.dumps({"pages": len(doc), "words": sum(r["words"] for r in records), "checks": records}))

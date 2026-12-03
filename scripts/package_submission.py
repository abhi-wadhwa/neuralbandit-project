"""Deterministic submission packages, gated on complete evidence and visual review.

Packaging uses only the standard library and streams payloads. The optional
rebuild command imports PyMuPDF only after compilation, in a separate tools env.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024
RELEASE = "submission-v1"
DOCUMENTS = {
    "paper": ("paper/neuralbandit_submission_draft.pdf", "main.tex"),
    "supplement": ("paper/neuralbandit_supplement.pdf", "supplement.tex"),
    "presentation": ("presentation/neuralbandit_presentation.pdf", "main.tex"),
}
EXCLUDED = {"build", "rendered", "render", "cache", "__pycache__", "reviews", "raw"}
SOURCE_SUFFIXES = {".tex", ".bib", ".cls", ".sty", ".bst", ".cfg"}
ASSET_SUFFIXES = SOURCE_SUFFIXES | {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
    ".csv",
    ".json",
    ".txt",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_name(name):
    path = PurePosixPath(name)
    require(
        name == path.as_posix()
        and bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and ":" not in name,
        f"Unsafe archive path: {name}",
    )
    return name


def inventory(root, kind):
    base = root / kind
    files = {}
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(base)
        if any(part in EXCLUDED for part in relative.parts) or path.name.endswith(
            (".tmp", ".part")
        ):
            continue
        if len(relative.parts) == 1:
            if kind == "presentation":
                included = path.name in {
                    "main.tex",
                    "README.md",
                    "SPEAKER_NOTES.md",
                    "DEMO_BACKUP.md",
                    "build.ps1",
                    "neuralbandit_presentation.pdf",
                }
            else:
                included = path.suffix in SOURCE_SUFFIXES | {
                    ".json",
                    ".pdf",
                    ".md",
                    ".py",
                    ".ps1",
                } and path.name not in {"validation.json", "outline.md"}
        else:
            allowed = (
                {"sections", "supplement_sections", "generated", "figures"}
                if kind == "paper"
                else {"generated", "figures"}
            )
            included = relative.parts[0] in allowed and path.suffix in ASSET_SUFFIXES
        if included:
            require(not path.is_symlink(), f"Source symlink is not a standalone asset: {path}")
            files[safe_name(relative.as_posix())] = path
    require("main.tex" in files and "README.md" in files, f"Incomplete {kind} source tree")
    if kind == "paper":
        require(
            "supplement.tex" in files and "references.bib" in files,
            "Missing supplement/bibliography",
        )
    return files


def compile_inputs(root):
    result = {}
    for kind in ("paper", "presentation"):
        for name, path in inventory(root, kind).items():
            if path.suffix in SOURCE_SUFFIXES or name.startswith("figures/"):
                result[path.relative_to(root).as_posix()] = digest(path)
    return result


def tex_dependencies(files):
    pattern = re.compile(
        r"\\(input|include|includegraphics|tablerows|bibliography)(?:\[[^\]]*\])?\{([^}]+)\}"
    )
    for name, path in files.items():
        if path.suffix != ".tex":
            continue
        for command, value in pattern.findall(path.read_text(encoding="utf-8-sig")):
            for target in value.split(",") if command == "bibliography" else [value]:
                require(
                    not any(c in target for c in ("#", "\\")),
                    f"Unresolved TeX dependency in {name}: {target}",
                )
                safe_name(target)
                suffixes = (
                    [""]
                    if Path(target).suffix
                    else (
                        [".bib"]
                        if command == "bibliography"
                        else (
                            [".pdf", ".png", ".jpg"] if command == "includegraphics" else [".tex"]
                        )
                    )
                )
                require(
                    any(target + suffix in files for suffix in suffixes),
                    f"Missing standalone dependency: {name} -> {target}",
                )


def structural_qa(root, path):
    record = read(path)
    require(record["structural_checks"] == "passed", "Structural PDF checks did not pass")
    require(
        record["script_sha256"] == digest(root / "paper/check_pdfs.py"), "Stale PDF checker receipt"
    )
    require(set(record["documents"]) == set(DOCUMENTS), "All three PDFs must be checked")
    renders = {}
    for label, (relative, _) in DOCUMENTS.items():
        document = record["documents"][label]
        require(
            document["path"] == relative and document["sha256"] == digest(root / relative),
            f"Stale PDF check: {label}",
        )
        count = len(document["pages"])
        require(
            count > 0 and (label != "paper" or 6 <= count <= 8),
            "Main paper must be six to eight pages",
        )
        require(
            [p["page"] for p in document["pages"]] == list(range(1, count + 1)),
            "Incomplete structural page coverage",
        )
        for number in range(1, count + 1):
            relative_render = document["rendered_directory"] + f"/page-{number}.png"
            safe_name(relative_render)
            renders[relative_render] = digest(root / relative_render)
    for relative, value in record["logs"].items():
        require(digest(root / relative) == value["sha256"], f"Stale typesetting log: {relative}")
    return record, renders


def qa_template(root, structural, output):
    require(not output.exists(), "QA template output must be new")
    record, renders = structural_qa(root, structural)
    template = {
        "status": "pending_visual_review",
        "review_type": "all_pages_visual_review",
        "reviewer": "",
        "structural_receipt_sha256": digest(structural),
        "source_inputs_sha256": compile_inputs(root),
        "rendered_pages_sha256": renders,
        "documents": {
            label: {
                "pdf_sha256": document["sha256"],
                "all_pages_reviewed": False,
                "required_pages": list(range(1, len(document["pages"]) + 1)),
                "reviewed_pages": [],
                "issues": [],
            }
            for label, document in record["documents"].items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    return {"status": template["status"], "output": str(output)}


def final_gates(root, structural, visual):
    require(
        structural.is_relative_to(root) and visual.is_relative_to(root),
        "Keep final QA receipts inside the source root for provenance",
    )
    # This existing standard-library-only verifier follows the complete paper,
    # reference, V4, V5 and original-figure receipt chains, including raw hashes.
    path = root / "presentation/make_assets.py"
    spec = importlib.util.spec_from_file_location("submission_talk_assets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs, _ = module.complete_inputs(root)
    followup = inputs.json("paper/followup_asset_manifest.json")
    inputs.bind(followup["outputs"])
    talk = inputs.json("presentation/generated/asset_manifest.json")
    require(
        talk["status"] == "complete_followup_talk_assets" and talk["added_frames"] == 5,
        "Final talk assets are missing",
    )
    inputs.file("presentation/make_assets.py", talk["generator_sha256"])
    inputs.bind(talk["inputs_sha256"])
    inputs.bind(talk["outputs_sha256"], "presentation/")
    require(
        (root / "paper/sections/reference_results.tex").is_file(),
        "Final reference section is missing",
    )
    record, renders = structural_qa(root, structural)
    qa = read(visual)
    require(
        qa["status"] == "passed"
        and qa["review_type"] == "all_pages_visual_review"
        and qa["reviewer"].strip(),
        "Visual review has not passed",
    )
    require(
        qa["structural_receipt_sha256"] == digest(structural),
        "Visual review refers to stale structural checks",
    )
    require(
        qa["source_inputs_sha256"] == compile_inputs(root),
        "LaTeX sources/figures changed after visual review",
    )
    require(qa["rendered_pages_sha256"] == renders, "Rendered pages changed after visual review")
    require(set(qa["documents"]) == set(DOCUMENTS), "Visual review must cover all three PDFs")
    for label, document in record["documents"].items():
        review = qa["documents"][label]
        require(
            review["pdf_sha256"] == document["sha256"]
            and review["all_pages_reviewed"] is True
            and review["reviewed_pages"] == list(range(1, len(document["pages"]) + 1))
            and not review["issues"],
            f"Incomplete/unresolved visual review: {label}",
        )
        inputs.file(document["path"], document["sha256"])
    for relative, value in qa["source_inputs_sha256"].items():
        inputs.file(relative, value)
    inputs.file(structural.relative_to(root).as_posix())
    inputs.file(visual.relative_to(root).as_posix())
    return inputs.hashes


def zip_info(name):
    info = zipfile.ZipInfo(safe_name(name), date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    info._compresslevel = 1
    return info


def stream_member(archive, name, stream, expected=None):
    result = hashlib.sha256()
    size = 0
    with archive.open(zip_info(name), "w", force_zip64=True) as destination:
        for block in iter(lambda: stream.read(CHUNK), b""):
            destination.write(block)
            result.update(block)
            size += len(block)
    value = {"sha256": result.hexdigest(), "bytes": size}
    require(expected is None or value["sha256"] == expected, f"Payload bytes changed: {name}")
    return value


def write_package(path, kind, files, gate_hashes, source_commit=None, expected_hashes=None):
    records = {}
    with zipfile.ZipFile(
        path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for name, source in sorted(files.items()):
            expected = (expected_hashes or {}).get(name) or digest(source)
            with source.open("rb") as stream:
                records[name] = stream_member(archive, name, stream, expected)
        manifest = {
            "schema_version": 1,
            "status": "complete_evidence_and_visual_qa_passed",
            "kind": kind,
            "release_tag": RELEASE,
            "source_commit": source_commit,
            "packager_sha256": digest(Path(__file__)),
            "gate_sha256": gate_hashes,
            "files": records,
            "documents": {
                label: {"pdf": Path(relative).name, "tex": tex}
                for label, (relative, tex) in DOCUMENTS.items()
                if (kind == "paper" and label != "presentation") or label == kind
            },
        }
        archive.writestr(
            zip_info("PACKAGE_MANIFEST.json"), json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
    require(verify_package(path) == manifest, "Package readback differs")
    return manifest


def verify_package(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate archive entry")
        manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        require(
            manifest["status"] == "complete_evidence_and_visual_qa_passed", "Package is not final"
        )
        require(
            set(names) == {"PACKAGE_MANIFEST.json", *manifest["files"]},
            "Manifest does not cover archive",
        )
        for name, expected in manifest["files"].items():
            safe_name(name)
            require(
                (archive.getinfo(name).external_attr >> 16) & 0o170000 != 0o120000,
                "Symlink in archive",
            )
            result = hashlib.sha256()
            count = 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(CHUNK), b""):
                    result.update(block)
                    count += len(block)
            require(
                result.hexdigest() == expected["sha256"] and count == expected["bytes"],
                f"Corrupt package member: {name}",
            )
    return manifest


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def source_package(root, path, commit, bound, gate_hashes):
    resolved = git(root, "rev-parse", commit + "^{commit}")
    require(
        resolved == git(root, "rev-parse", "HEAD"), "Source snapshot must use the final HEAD commit"
    )
    require(
        not git(root, "status", "--porcelain", "--untracked-files=normal"),
        "Commit the final eligible source tree before source packaging",
    )
    # Raw evidence/caches and compiler intermediates are deliberately external.
    external_prefixes = (
        "runs/",
        "data/",
        "paper/build/",
        "paper/rendered/",
        "presentation/build/",
        "presentation/rendered/",
    )
    required = {
        name
        for name in bound
        if not name.startswith(external_prefixes)
        and not (
            name.startswith("artifacts/sources/") and Path(name).suffix in {".pdf", ".png", ".zip"}
        )
    }
    records = {}
    process = subprocess.Popen(
        ["git", "archive", "--format=tar", resolved], cwd=root, stdout=subprocess.PIPE
    )
    try:
        with (
            tarfile.open(fileobj=process.stdout, mode="r|") as source,
            zipfile.ZipFile(
                path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
            ) as archive,
        ):
            for member in source:
                if member.isdir():
                    continue
                require(member.isfile(), f"Unsupported Git archive member: {member.name}")
                name = safe_name(member.name)
                require(
                    not name.startswith(
                        (
                            ".venv/",
                            "runs/",
                            "data/",
                            "dist/",
                            "paper/build/",
                            "paper/rendered/",
                            "presentation/build/",
                            "presentation/rendered/",
                        )
                    ),
                    f"Raw/cache/build data must not enter the source snapshot: {name}",
                )
                stream = source.extractfile(member)
                require(stream is not None, f"Missing Git blob: {name}")
                with stream:
                    records[name] = stream_member(archive, name, stream, bound.get(name))
            require(process.wait() == 0, "Git archive failed")
            require(
                required.issubset(records),
                f"Bound source inputs absent from commit: {sorted(required - records.keys())}",
            )
            manifest = {
                "schema_version": 1,
                "status": "complete_evidence_and_visual_qa_passed",
                "kind": "source",
                "release_tag": RELEASE,
                "source_commit": resolved,
                "packager_sha256": digest(Path(__file__)),
                "gate_sha256": gate_hashes,
                "bound_publication_inputs_compared_to_git_blobs": len(required),
                "files": records,
                "documents": {},
            }
            archive.writestr(
                zip_info("PACKAGE_MANIFEST.json"),
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            )
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
        if process.stdout:
            process.stdout.close()
    require(verify_package(path) == manifest, "Source package readback differs")
    return resolved


def raw_assets(root):
    files = []
    legacy = root / "dist/v4/neuralbandit-v3-raw-evidence.zip"
    old = read(root / "artifacts/submission_portability_v4_final.json")
    require(digest(legacy) == old["evidence_archive_sha256"], "Original V3 raw archive changed")
    files.append(legacy)
    for study, count, rounds in [
        ("v5", 240, 4000000),
        ("extension", 600, 18000000),
        ("reference", 100, 250000000),
    ]:
        directory = root / ("dist/release-evidence-" + study)
        receipt = read(directory / "export_receipt.json")
        require(
            receipt["status"] == "passed"
            and receipt["complete_study_runs"] == count
            and receipt["complete_study_rounds"] == rounds
            and receipt["streamed_and_readback_sha256_verified"],
            f"Incomplete raw archive export: {study}",
        )
        require(
            len(receipt["archives"]) == (10 if study == "reference" else 1),
            "Wrong archive shard count",
        )
        for record in receipt["archives"]:
            safe_name(record["filename"])
            path = directory / record["filename"]
            require(
                path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
                f"Raw archive differs from export receipt: {path.name}",
            )
            files.append(path)
    return files


def build(root, output, structural, visual, source_commit=None):
    require(not output.exists(), "Final package output directory must be new")
    bound = final_gates(root, structural, visual)
    external = raw_assets(root)  # Stream verification; do not duplicate large ZIPs.
    inventories = {kind: inventory(root, kind) for kind in ("paper", "presentation")}
    for files in inventories.values():
        tex_dependencies(files)
        files["provenance/structural_qa.json"] = structural
        files["provenance/visual_qa.json"] = visual
        for path in files.values():
            relative = path.relative_to(root).as_posix()
            current = digest(path)
            require(
                relative not in bound or bound[relative] == current,
                f"Publication input changed after gate: {relative}",
            )
            bound[relative] = current
    gate_hashes = {
        "paper_followup_manifest": digest(root / "paper/followup_asset_manifest.json"),
        "presentation_asset_manifest": digest(root / "presentation/generated/asset_manifest.json"),
        "structural_qa": digest(structural),
        "visual_qa": digest(visual),
    }
    resolved_commit = git(root, "rev-parse", source_commit + "^{commit}") if source_commit else None
    output.mkdir(parents=True)
    names = []
    for kind, files in inventories.items():
        name = f"neuralbandit-{kind}-latex.zip"
        expected = {
            name: bound.get(path.relative_to(root).as_posix(), digest(path))
            for name, path in files.items()
        }
        write_package(
            output / (name + ".part"), kind, files, gate_hashes, resolved_commit, expected
        )
        names.append(name)
    commit = None
    if source_commit:
        name = "neuralbandit-source.zip"
        commit = source_package(root, output / (name + ".part"), source_commit, bound, gate_hashes)
        names.append(name)
    for name in names:
        (output / (name + ".part")).rename(output / name)
    payloads = [output / name for name in names]
    payloads += [root / relative for relative, _ in DOCUMENTS.values()]
    payloads += external
    require(len({p.name for p in payloads}) == len(payloads), "Release asset filenames collide")
    manifest = {
        "status": "packages_verified_ready_for_extracted_rebuild",
        "release_tag": RELEASE,
        "release_url": "https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/"
        + RELEASE,
        "source_commit": commit,
        "packager_sha256": digest(Path(__file__)),
        "scope": "Local packaging only; no release created, uploaded, or pushed",
        "assets": [
            {
                "filename": p.name,
                "local_path": str(p.resolve()),
                "bytes": p.stat().st_size,
                "sha256": digest(p),
                "role": "raw_evidence"
                if p in external
                else ("pdf" if p.suffix == ".pdf" else "source_package"),
            }
            for p in payloads
        ],
    }
    (output / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output / "SHA256SUMS.txt").write_text(
        "".join(r["sha256"] + "  " + r["filename"] + "\n" for r in manifest["assets"]),
        encoding="utf-8",
    )
    return manifest


def pdf_signature(path, render_directory):
    try:
        import pymupdf
    except ImportError as error:
        raise RuntimeError(
            "Rebuild comparison needs PyMuPDF in a separate PDF-tools environment; see SUBMISSION_PACKAGING.md"
        ) from error
    render_directory.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(path) as document:
        for number, page in enumerate(document, 1):
            text = unicodedata.normalize("NFC", " ".join(page.get_text().split()))
            pixels = page.get_pixmap(
                matrix=pymupdf.Matrix(96 / 72, 96 / 72), colorspace=pymupdf.csRGB, alpha=False
            )
            pixels.save(render_directory / f"page-{number}.png")
            pages.append(
                {
                    "page": number,
                    "size_points": [round(page.rect.width, 6), round(page.rect.height, 6)],
                    "rotation": page.rotation,
                    "normalized_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "render_rgb_sha256": hashlib.sha256(pixels.samples).hexdigest(),
                    "render_size": [pixels.width, pixels.height, pixels.n],
                }
            )
            del pixels
    return {
        "raw_pdf_sha256": digest(path),
        "normalized_pdf_content_sha256": hashlib.sha256(canonical(pages)).hexdigest(),
        "pages": pages,
        "renderer": "PyMuPDF " + pymupdf.__version__,
    }


def rebuild(archive_path, output, tectonic):
    require(not output.exists(), "Extracted rebuild directory must be new")
    manifest = verify_package(archive_path)
    require(
        manifest["kind"] in {"paper", "presentation"},
        "Rebuild a standalone LaTeX archive, not the research source archive",
    )
    output.mkdir(parents=True)
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            destination = output / safe_name(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, CHUNK)
    compiled = output / "build"
    compiled.mkdir()
    reports = {}
    environment = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    for name in ("TEXINPUTS", "BIBINPUTS", "BSTINPUTS", "TEXMFOUTPUT"):
        environment.pop(name, None)
    for label, document in manifest["documents"].items():
        command = [
            str(tectonic),
            "--keep-logs",
            "--keep-intermediates",
            "--outdir",
            "build",
            document["tex"],
        ]
        with (compiled / (label + "_compiler.txt")).open("w", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=output,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        log = (compiled / (Path(document["tex"]).stem + ".log")).read_text(
            encoding="utf-8", errors="replace"
        )
        bad = re.findall(
            r"(?mi)^.*(?:Overfull \\[hv]box|Missing character|undefined references|Citation .+ undefined|Reference .+ undefined).*$",
            log,
        )
        require(not bad, f"Extracted build has typesetting errors: {bad}")
        original = pdf_signature(
            output / document["pdf"], output / "verification" / label / "original"
        )
        fresh = pdf_signature(
            compiled / (Path(document["tex"]).stem + ".pdf"),
            output / "verification" / label / "rebuilt",
        )
        require(
            original["normalized_pdf_content_sha256"] == fresh["normalized_pdf_content_sha256"],
            f"Rebuilt {label} text/page geometry/render differs; inspect verification renders",
        )
        reports[label] = {"original": original, "rebuilt": fresh, "normalized_content_equal": True}
    receipt = {
        "status": "extracted_compile_text_and_render_match",
        "archive_sha256": digest(archive_path),
        "tectonic_version": subprocess.check_output(
            [str(tectonic), "--version"], text=True
        ).strip(),
        "working_directory": str(output.resolve()),
        "documents": reports,
        "scope": "Fresh extracted LaTeX compilation; normalized PDF identity combines page geometry, normalized text, and exact96dpiRGB pixels. Raw PDF timestamps/object numbering may differ. No experiments run.",
    }
    (output / "rebuild_validation.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def self_test():
    with tempfile.TemporaryDirectory(prefix="submission_packaging_test_") as temporary:
        root = Path(temporary)
        source = root / "main.tex"
        source.write_text("deterministic fixture", encoding="utf-8")
        paths = [root / "one.zip", root / "two.zip"]
        for path in paths:
            write_package(
                path, "fixture", {"main.tex": source}, {"fixture": "not_research_evidence"}
            )
        require(digest(paths[0]) == digest(paths[1]), "ZIP creation is not deterministic")
        for name in ("../escape", "C:/absolute", "a\\b", "a//b"):
            try:
                safe_name(name)
            except ValueError:
                pass
            else:
                raise AssertionError("Unsafe archive path accepted")
        source.write_text(r"\input{absent}", encoding="utf-8")
        try:
            tex_dependencies({"main.tex": source})
        except ValueError:
            pass
        else:
            raise AssertionError("Missing standalone dependency accepted")
        with zipfile.ZipFile(paths[0], "a") as archive:
            archive.writestr("extra.txt", "unmanifested")
        try:
            verify_package(paths[0])
        except ValueError:
            pass
        else:
            raise AssertionError("Unmanifested archive member accepted")
        # A clean working tree can still differ from Git blob bytes after EOL
        # normalization. Exercise both rejection and exact-byte success in an
        # isolated disposable repository; no project commit is made.
        repository = root / "git_fixture"
        repository.mkdir()
        hooks = root / "empty_hooks"
        hooks.mkdir()
        prefix = [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.hooksPath=" + str(hooks),
            "-c",
            "user.name=Archive Fixture",
            "-c",
            "user.email=fixture@example.invalid",
        ]

        def fixture_git(*args):
            subprocess.run(
                prefix + list(args),
                cwd=repository,
                capture_output=True,
                check=True,
            )

        fixture_git("init", "-q")
        fixture_git("config", "core.autocrlf", "false")
        (repository / ".gitattributes").write_bytes(b"*.tex text eol=lf\n")
        (repository / "paper").mkdir()
        tex = repository / "paper/table.tex"
        tex.write_bytes(b"fixture\r\n")
        fixture_git("add", ".")
        fixture_git("commit", "-qm", "Disposable archive fixture", "--no-gpg-sign")
        try:
            source_package(
                repository,
                root / "git_mismatch.zip.part",
                "HEAD",
                {"paper/table.tex": digest(tex)},
                {},
            )
        except ValueError as error:
            require(
                "Payload bytes changed" in str(error),
                "Git-byte fixture failed for an unrelated reason",
            )
        else:
            raise AssertionError("Git line-ending normalization bypassed bound-byte check")
        tex.write_bytes(b"fixture\n")
        fixture_git("add", "paper/table.tex")
        fixture_status = git(repository, "status", "--porcelain", "--untracked-files=normal")
        require(not fixture_status, f"Exact-byte fixture unexpectedly dirty: {fixture_status}")
        source_package(
            repository, root / "git_exact.zip", "HEAD", {"paper/table.tex": digest(tex)}, {}
        )
    return {
        "status": "passed",
        "checks": 9,
        "final_packages_created": False,
        "research_inputs_read": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["inventory", "qa-template", "build", "verify", "rebuild", "self-test"]
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--structural-qa", type=Path, default=Path("paper/validation_v5.json"))
    parser.add_argument(
        "--visual-qa", type=Path, default=Path("artifacts/submission_visual_qa.json")
    )
    parser.add_argument("--source-commit")
    parser.add_argument("--tectonic", type=Path, default=Path("tectonic"))
    args = parser.parse_args()
    root = args.root.resolve()
    structural = (root / args.structural_qa).resolve()
    visual = (root / args.visual_qa).resolve()
    if args.command == "inventory":
        result = {
            "status": "inventory_only_not_final",
            "files": {kind: sorted(inventory(root, kind)) for kind in ("paper", "presentation")},
            "gate_files_present": {
                name: (root / name).is_file()
                for name in (
                    "paper/followup_asset_manifest.json",
                    "presentation/generated/asset_manifest.json",
                    "paper/validation_v5.json",
                    "artifacts/submission_visual_qa.json",
                )
            },
        }
    elif args.command == "self-test":
        result = self_test()
    elif args.command in {"verify", "rebuild"}:
        require(args.archive is not None, "--archive is required")
        if args.command == "verify":
            manifest = verify_package(args.archive)
            result = {
                "status": "passed",
                "archive_sha256": digest(args.archive),
                "kind": manifest["kind"],
                "files": len(manifest["files"]),
            }
        else:
            require(args.output is not None, "--output is required for a fresh extracted rebuild")
            result = rebuild(args.archive.resolve(), args.output.resolve(), args.tectonic)
    elif args.command == "qa-template":
        require(args.output is not None, "--output is required")
        result = qa_template(root, structural, args.output.resolve())
    else:
        output = args.output.resolve() if args.output else root / "dist" / RELEASE
        result = build(root, output, structural, visual, args.source_commit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

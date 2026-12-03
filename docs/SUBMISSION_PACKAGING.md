# Final submission packaging

The planned release is `submission-v1`:
<https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1>.
The URL is a release destination, not a claim that publication has occurred.
`scripts/package_submission.py` only works on local files. It never creates a
GitHub release, uploads an asset, commits, or pushes.

The commands below assume Python 3.12, Git, and `uv` are installed, with `uv`
and Git available on `PATH`. Check this first with `Get-Command uv,git` in
PowerShell. If `uv` is installed outside `PATH`, use PowerShell's call operator
with its actual full executable path in place of `uv`. For a maintainer who
already has this project's environment, the standard-library packaging commands
can instead start with `./.venv/Scripts/python.exe scripts/package_submission.py`
on Windows, or `./.venv/bin/python scripts/package_submission.py` on Linux/macOS.
The extracted PDF rebuild additionally needs Tectonic and the separate PDF-tools
environment described below. A missing `uv` command is a prerequisite problem,
not an experiment or integrity-check failure.

The default final output directory is `dist/submission-v1`. Final packaging is
blocked until the complete scientific evidence, publication assets, PDF checks,
visual review, and raw-evidence exports all pass. A completed negative result
is valid evidence; agreement with a hoped-for result is never a packaging gate.

## Available before the reference finishes

These commands do not compile PDFs, run learners, or create final packages:

```powershell
uv run --frozen python scripts/package_submission.py inventory
uv run --frozen python scripts/package_submission.py self-test
```

Inventory lists eligible paper/talk files and reports which final gate files
are present. It is explicitly not a final-readiness certificate. The small
standard-library tests check deterministic ZIP bytes, safe names, rejection of
missing LaTeX dependencies, and detection of unmanifested archive contents.
A disposable temporary Git repository also verifies rejection of normalized
Git blob bytes that differ from a bound working file, and acceptance of exact
bytes. This creates no commit in the project repository.

## Finish the documents and their evidence first

The reference needs all 100 runs and 250 million rounds, its final analysis and
independent audit. V4 needs all 600 runs and 18 million rounds. V5 needs the
complete 80-run development and 160-run confirmation cohorts. The final
paper/talk asset generators follow these completed receipt chains and verify
the recorded hashes. Do not synthesize their success files while work remains
pending.

After the required reference publication assets and all other study analyses
exist, the normal source-root workflow is:

```powershell
uv run --frozen python paper/make_assets.py
uv run --frozen python paper/make_followup_assets.py
uv run --frozen python presentation/make_assets.py
./paper/build.ps1
./presentation/build.ps1
```

The three PDF filenames are currently
`paper/neuralbandit_submission_draft.pdf`, `paper/neuralbandit_supplement.pdf`,
and `presentation/neuralbandit_presentation.pdf`. Final readiness is established
by their checks and review receipts, not inferred from a filename. Author
metadata remains the separately deferred editing decision.

Run the structural/render checker in a PDF-tools environment. PyMuPDF is an
optional publication tool, not a change to the frozen research dependencies:

```powershell
uv run --no-project --python 3.12 --with pymupdf python paper/check_pdfs.py
uv run --frozen python scripts/package_submission.py qa-template --output artifacts/submission_visual_qa.json
```

The first command writes `paper/validation_v5.json`, checks the main paper's
6--8 page limit, embedded fonts, missing/clipped text, unfinished-result text,
and compiler diagnostics, and renders all pages. The second creates a
**pending** visual-review template, never an approval. Existing template paths
are not overwritten.

Inspect every rendered page of the paper, supplement and presentation. Resolve
overlap, overflow, illegible labels, broken equations and other defects before
recording review. If sources or PDFs change, rerun the build/checks and create a
new template. After review, fill in these fields in that exact template:

- `status`: `passed`;
- `reviewer`: the reviewer or agent identifier;
- for every document, `all_pages_reviewed`: `true`;
- `reviewed_pages`: every page number in ascending order;
- `issues`: an empty list only after all identified issues are resolved.

Keep its recorded PDF, rendered-page, structural-receipt and LaTeX/figure
hashes unchanged. The packager recomputes them and requires complete page
coverage. It does not equate successful automated structural checks with a
visual review. A different receipt path can be selected with `--visual-qa`;
the structural path can be selected with `--structural-qa`.

## Complete the separate raw-evidence exports

Follow [FOLLOWUP_EVIDENCE_EXPORT.md](FOLLOWUP_EVIDENCE_EXPORT.md). Final package
indexing expects these previously verified assets:

- the original V3 archive under `dist/v4/`, bound by the completed portability
  receipt;
- `dist/release-evidence-v5/export_receipt.json` and its V5 ZIP;
- `dist/release-evidence-extension/export_receipt.json` and its V4 ZIP;
- `dist/release-evidence-reference/export_receipt.json` and all ten reference
  method/environment shards.

The packager streams each whole archive hash and checks its exported size and
receipt. It lists the raw archives in the release checksums without copying
hundreds of megabytes into another directory. No partial reference archive
can satisfy the required 100-run/250-million-round receipt and ten-shard gate.

## Commit the source, then create local packages

Commit the finalized eligible source, documentation, compact evidence, PDFs and
QA receipts before requesting the optional research-source ZIP. Raw archives,
datasets, caches, compiler output and rendered-page directories remain outside
Git. This packaging script does not perform the commit.

```powershell
uv run --frozen python scripts/package_submission.py build --source-commit HEAD
```

An alternative fresh destination is selected with `--output`. Existing package
directories are never overwritten. Omitting `--source-commit` creates the two
standalone LaTeX packages but does not create a research-source snapshot.

The outputs are:

- `neuralbandit-paper-latex.zip`: main paper, supplement, bibliography, editable
  sources, generated tables/data, local figures, build/helper files, current
  manifests, documentation and compact structural/visual provenance;
- `neuralbandit-presentation-latex.zip`: the Beamer source, local figures,
  generated frames/manifests, README, timed speaker notes, demonstration backup,
  build script and compiled talk PDF;
- `neuralbandit-source.zip`, when requested: the exact final Git commit's
  eligible tree, with a source-commit identifier and provenance checks;
- `release_manifest.json` and `SHA256SUMS.txt`: separate entries for the LaTeX
  ZIPs, optional source ZIP, all three PDFs, and all raw-evidence archives.

The talk archive deliberately excludes `demo.py`: the demo belongs to the full
repository and its locked research environment. Neither standalone document
archive needs raw checkpoints to compile from its included numerical assets.
Regenerating those assets requires the matching full repository and evidence.
Build/render/cache directories and historical review files are excluded.

Every ZIP is streamed with DEFLATE level 1, sorted member names, fixed timestamps
and fixed file permissions. Every payload has a SHA-256 and byte count in
`PACKAGE_MANIFEST.json`, followed by a complete streamed readback. Identical
inputs produce identical ZIP bytes with the same Python/zlib implementation.
`.part` files are not final assets; final
names are published locally only after every requested package passes.

The source snapshot must be the current clean `HEAD`. Its content comes from
`git archive`, not a filesystem walk. Each bound, Git-eligible publication input
is compared byte-for-byte by SHA-256 with its actual Git blob during streaming.
This catches line-ending normalization that `git status` alone can hide.
Missing bound source inputs or changed Git bytes cause refusal. Raw observations,
downloaded caches and compiler/render intermediates are explicitly external.
The existing `.gitattributes` rules preserve checksummed script/config/artifact
and paper/presentation bytes; the packager does not modify source files to force
agreement.

## Rebuild from a fresh extraction and compare every page

Do this only after final packages exist. Use a new directory outside the original
project; no experiments run. On Windows, the existing local Tectonic path is
shown below. On another system, provide that system's executable or `tectonic`
when it is on `PATH`.

```powershell
$submissionCheckRoot = Join-Path $env:TEMP ('neuralbandit-release-' + [guid]::NewGuid().ToString('N'))
$submissionTectonic = Join-Path $env:LOCALAPPDATA 'Programs/Tectonic/tectonic.exe'
uv run --no-project --python 3.12 --with pymupdf python scripts/package_submission.py rebuild --archive dist/submission-v1/neuralbandit-paper-latex.zip --output (Join-Path $submissionCheckRoot 'paper') --tectonic $submissionTectonic
uv run --no-project --python 3.12 --with pymupdf python scripts/package_submission.py rebuild --archive dist/submission-v1/neuralbandit-presentation-latex.zip --output (Join-Path $submissionCheckRoot 'presentation') --tectonic $submissionTectonic
```

The rebuild route verifies every archive member before extraction, rejects path
traversal and symlinks, compiles sequentially with the extraction directory as
its working directory, and clears inherited TeX/bibliography search-path
overrides. Tectonic may use its global package cache; an uncached installation
may need network access to acquire TeX packages. No original-project asset path
is passed to the compiler.

For every PDF page it compares geometry, normalized Unicode text with collapsed
whitespace, and exact RGB render bytes at 96 DPI using the same renderer. These
form a **normalized PDF content fingerprint**, not a claim of byte-identical
PDF serialization. Raw PDF hashes are recorded separately: timestamps, IDs or
object numbering can differ without changing text or appearance. Any text,
geometry, or pixel difference fails the comparison and leaves paired PNGs for
inspection. Do not weaken comparison tolerances to conceal a layout change.

Each extraction writes `rebuild_validation.json`, compiler logs, and paired
original/rebuilt renders. Its success status is
`extracted_compile_text_and_render_match`. This establishes portable document
compilation, not a fresh scientific experiment or a second independent study.
Copy the small rebuild receipts into the ignored release directory, preserving
the clean source commit used for packaging:

```powershell
Copy-Item -LiteralPath (Join-Path $submissionCheckRoot 'paper/rebuild_validation.json') -Destination dist/submission-v1/paper_rebuild_validation.json
Copy-Item -LiteralPath (Join-Path $submissionCheckRoot 'presentation/rebuild_validation.json') -Destination dist/submission-v1/presentation_rebuild_validation.json
```

Keep these receipts with final release records; the packager's earlier status
is deliberately only `packages_verified_ready_for_extracted_rebuild`.

A fast archive-only integrity check needs no TeX or PDF tools:

```powershell
python scripts/package_submission.py verify --archive dist/submission-v1/neuralbandit-paper-latex.zip
```

Only after the source/evidence checks, visual review, packaging and extracted
rebuild comparisons succeed should the parent release workflow publish the
planned tag and upload the separately indexed assets.

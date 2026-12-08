# Manuscript, supplement and submission guide

**Current final course package — December 8, 2026:** Use the named
[eight-page paper](../submission/paper.pdf), [six-page supplement](../submission/supplement.pdf),
and [sixteen-slide presentation](../submission/presentation.pdf).
The final source snapshot and delivery are pinned by `course-final-2026-12-08`.
Run `python3 scripts/build_submission.py --output submission` with TeX Live/MacTeX
and Poppler. See the [assignment checklist](../SUBMISSION.md),
[current review](reviews/07_final_course_review.md), and
[final validation receipt](../submission/final_validation.json).
Historical filenames, seven-page counts, metadata decisions, and validation
records below refer to earlier snapshots. They do not certify the named final PDFs.

## Earlier version records

**Named course version — 5 December 2026:** The current manuscript has been
rewritten for clarity and uses **Abhi Wadhwa**, with a name-only title block.
The supplement uses the same author details. Both omit anonymous-review line
numbers. Numerical assets, figures, citations, and experimental code are
unchanged. Run `bash paper/build-course.sh` from the repository root with a
standard TeX Live installation and `latexmk`; named PDFs are written to
`output/pdf/`. Fresh checks for this version are recorded separately in
`output/pdf/course_submission_validation.json`. The original PDF filenames,
December 3 release, and validation records below describe the archived anonymous
version and do not certify this revision.

**Revisiting Reward Learning in Neural Bandit Committees** is an editable ACM-style research/course submission. The main source integrates the historical reference, V3 reward-fitting confirmation, V4 direct original-method comparisons and real-data extensions, and V5 committee-size confirmation. The supplement preserves detailed V3 derivations, the eight-cell development factorial and fitting diagnostics, plus a separate exploratory reference class-balance section. The original release deferred author metadata; the current named course version uses the name-only title block described above.

As of 3 December 2026, all declared matrices contain **1,300 completed runs / 279.2 million online rounds**: 1,200 V3–V5 runs plus the separate 100-run historical reference. The independent reference gate and final paper/slide asset extraction passed. The reconstruction **did not recover the original neural advantage**. Current structural checks pass for the **7-page main paper, 6-page supplement and 16-slide presentation**; all **29 pages passed visual review**. The versioned visual, package and delivery records below establish their respective final gates. Do not treat an older PDF or validation receipt as approval of changed source.

## Review the sources and evidence

| Item | Entry point / guide | Status |
|---|---|---|
| Main manuscript | [main.tex](main.tex), [sections/](sections/) | Completed reference and V3/V4/V5 results integrated |
| Detailed supplement | [supplement.tex](supplement.tex), [supplement_sections/](supplement_sections/) | Detailed V3 study plus separately scoped exploratory reference micro/macro analysis |
| Main draft PDF | [neuralbandit_submission_draft.pdf](neuralbandit_submission_draft.pdf) | Seven pages; structural and all-page visual checks passed |
| Supplement PDF | [neuralbandit_supplement.pdf](neuralbandit_supplement.pdf) | Six pages; structural and all-page visual checks passed |
| Presentation and demo | [presentation guide](../presentation/README.md) | Sixteen slides; complete-study assets and visual review passed |
| Scientific provenance | [EVIDENCE.md](EVIDENCE.md) | Claim-to-artifact map and archive status |
| Remaining work | [FINALIZE.md](FINALIZE.md) | Course-delivery gates versus further research gaps |
| Current readiness review | [review 06](reviews/06_submission_readiness.md) | Completed reference outcome, prior reviews and remaining research/delivery limits |

The current scientific conclusions must survive editing: V4's primary UNW improvement over matched conditional NB2 is **22.36%**, and UNW beats that control in all six tasks. **LinUCB wins five of six tasks; UNW makes 5.73% more mistakes than marginal IPS on changing CoverType.** V5 uses **86.19% fewer trainable weights**, but its regret-superiority support rule **fails (p = .109375)**. The abstract and results disclose these negative outcomes.

The reference's stationary final-100k accuracy is **NB2 63.17%, NB3 62.23%**, below the source's rounded 76% and 73%; LinUCB reaches **72.06%** versus 72%. Under changing labels, Banditron has the lowest mean cumulative mistakes and linear Thompson sampling the highest final-window accuracy. Banditron's paired cumulative advantage over NB2 has a descriptive interval including zero. Disclosed reconstruction choices and unavailable source code prevent assigning the neural discrepancy to one cause or treating it as a refutation. The supplement's micro/macro table covers all 100 runs and 700 class/seed cells, with zero new tests or tuning; it does not establish that class imbalance caused the discrepancy.

## Edit and compile

Prose belongs in `sections/` and `supplement_sections/`; citations in `references.bib`; eventual author details in `metadata.tex`. `generated/` and `figures/` contain extracted numerical assets. Do not edit numbers manually. Compiling included assets needs no learner or Python experiment.

From the project root on Windows:

```powershell
./paper/build.ps1
```

The script compiles both `main.tex` and `supplement.tex` with Tectonic and copies their PDFs to `neuralbandit_submission_draft.pdf` and `neuralbandit_supplement.pdf`. It accepts `-Tectonic 'C:/path/to/tectonic.exe'` if the executable is not installed in a recognized location. Initial Tectonic builds may download TeX packages.

From this directory on another platform:

```sh
mkdir -p build
tectonic --keep-logs --keep-intermediates --outdir build main.tex
tectonic --keep-logs --keep-intermediates --outdir build supplement.tex
```

For Overleaf, upload the final standalone LaTeX archive once it is rebuilt, or upload these source directories with their relative paths preserved. Set `main.tex` as the main document; compile `supplement.tex` separately. XeLaTeX with the standard `acmart` class matches the Tectonic engine family. Uploading and compiling in Overleaf has not been claimed as an executed check. The old `dist/v3/neuralbandit_submission_latex.zip` is a historical V3 package, not the integrated paper.

Current main-paper class options are `sigconf,nonacm,pbalance=true`. The title block contains Abhi Wadhwa only, and review line numbers are disabled. The named manuscript is eight pages, within the recorded 6–8-page course brief; its supplement is six pages. The fresh course-version validation record is separate from the original seven-page anonymous release. Follow the actual course requirements for page limits, supplementary material, and assistance disclosures.

## Regenerate numerical assets only through their gates

With matching source and the original archived raw evidence available, V3 assets can be regenerated with:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --frozen python paper/make_assets.py
```

The follow-up extractor requires **all** reference, V4 and V5 completion/validation records. The archived studies have passed these gates. With matching evidence, the extraction sequence is:

```powershell
uv run --frozen python paper/make_followup_assets.py
uv run --frozen python presentation/make_assets.py
./paper/build.ps1
./presentation/build.ps1
```

The release already contains the bound reference publication and class-balance outputs. Preserve them. To independently regenerate those outputs, use a new directory with `scripts/reference_v4_publication.py --output artifacts/my_reference_publication` or `scripts/reference_v4_class_balance.py --output artifacts/my_reference_class_balance`; both refuse existing output directories. These check copies do not replace the recorded publication chain. Use the [follow-up reproduction guide](../docs/FOLLOWUP_REPRODUCTION.md) to audit archived observations with a new receipt path.

The independent reference checker audits the recorded accelerated execution and its provenance; it is not a generic certification of a fresh execution on another platform. Partial reference runs cannot satisfy the gate. The asset scripts extract existing results, never select/tune learners or change statistical families. `asset_manifest.json`, `followup_asset_manifest.json` and the presentation manifest bind their respective inputs/outputs; old manifests do not certify later edits.

Render and inspect every final page after substantive changes. A separate rendering environment preserves scientific dependencies:

```powershell
uv run --no-project --python 3.12 --with pymupdf python paper/render_pdf.py paper/neuralbandit_submission_draft.pdf --output paper/rendered_final
```

Check pagination, references, table widths, labels, glyphs and clipped text. `validation_v5.json` records the current 7/6/16-page structural pass, with no flagged overfull, missing or undefined content. `artifacts/submission_visual_qa.json` is the all-page visual approval required before packaging. The older `validation.json` records the previous V3 draft and does **not** validate the integrated paper.

Fresh extracted compilation of both standalone ZIPs must pass before publication. The [paper rebuild record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/paper_rebuild_validation.json) and [presentation rebuild record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/presentation_rebuild_validation.json) establish agreement of normalized PDF text and page renders with the reviewed originals. The [remote-delivery record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/remote_delivery_validation.json) establishes uploaded commit/tag and asset checks. These are required release records, not claims that their checks passed merely because the URLs are listed.

## Packages and access

The private code repository is [abhi-wadhwa/neuralbandit-project](https://github.com/abhi-wadhwa/neuralbandit-project). Final commit/tag, reviewer access and release downloads must be verified before delivery. Raw evidence is separate from Git history and from the small typesetting archives; [EVIDENCE.md](EVIDENCE.md) maps all thirteen locally verified raw ZIPs to their release destinations and receipts. The final local software run passed **195 pytest tests and Ruff**; the separate reference checker passed **36 fixtures**, in addition to the complete 100-run audit.

The release destination is [submission-v1](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1), built locally under `dist/submission-v1`. Its [release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) identifies the source ZIP, standalone [paper/supplement LaTeX ZIP](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-paper-latex.zip), [Beamer ZIP](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-presentation-latex.zip), PDFs, evidence receipts and raw archives, including all ten reference shards. Destination links do not certify that publication or access checks have occurred. Give intended reviewers private-repository access, have them accept it, and check that they can open the pinned release and download the required files. The archived release retains anonymous metadata; current course sources use Abhi Wadhwa as requested.

The package supports substantive course review; its current QA and release records establish delivery checks, while author decisions and intended-reviewer access remain explicit responsibilities. The modern-neural-baseline, tuned drift-aware baseline and novelty gaps matter for a stronger WWW research submission; acceptance is not guaranteed by formatting, test counts or artifact integrity.

# Archived project overview — December 3, 2026

This is the previous root README, retained as historical context. Links in the archived body have been adjusted for this directory. Use the [current README](../README.md)
and [final checklist](../SUBMISSION.md) for the named course submission.

A reproducible research project on neural contextual-bandit committees, with an ACM-style paper, detailed supplement and editable presentation. The project reconstructs the NeuralBandit mechanisms, evaluates controlled reward-fitting changes, and tests a smaller committee without hiding adverse results.

**Status — 3 December 2026:** All declared scientific matrices are complete: **1,300 runs / 279.2 million online rounds**, including the independently checked historical CoverType reference. The reconstruction **did not recover the original neural advantage**. The integrated PDFs pass structural checks at **7 main-paper pages, 6 supplement pages and 16 slides**; all **29 pages** passed visual review. Final delivery is established by the versioned QA, package-rebuild and remote-delivery records described below. Author and affiliation metadata remain deferred.

Start with the [paper and editing guide](../paper/README.md), [evidence map](../paper/EVIDENCE.md), [finalization checklist](../paper/FINALIZE.md), [current readiness review](../paper/reviews/06_submission_readiness.md), and [presentation/demo guide](../presentation/README.md). The repository is [abhi-wadhwa/neuralbandit-project](https://github.com/abhi-wadhwa/neuralbandit-project), currently private; reviewers need access. The release destinations below do not by themselves establish that publication or access verification has occurred.

## What the completed studies establish

| Study | Completed runs | Online rounds | Main finding |
|---|---:|---:|---|
| V3 reward-fitting development + confirmation | 200 + 160 | 7.2 million | UNW beats marginal IPS by 17.04% on irregular and 27.58% on stationary synthetic streams; LinUCB remains better |
| V4 direct comparison and broader tasks | 600 | 18 million | UNW beats matched conditional NB2 on all six tasks; primary reduction 22.36% |
| V5 committee-size development + confirmation | 80 + 160 | 4 million | Three-rate committee has 86.19% fewer trainable weights; regret-superiority support rule is **not met** |
| Historical reference | 100 | 250 million | NB2/NB3 stationary accuracy falls below the source and the reconstructed linear baselines |
| **Completed total** | **1,300** | **279.2 million** | Separate designs and statistical families; not pooled |

In the historical reference, final-100k stationary accuracy is **63.17% for NB2 and 62.23% for NB3**, versus the source's rounded 76% and 73%. LinUCB reaches **72.06%**, versus the reported 72%. This is a completed reconstruction with disclosed choices, not a successful numerical replication or evidence that the original paper is wrong. Under changing labels, Banditron has the lowest mean cumulative mistakes, while linear Thompson sampling has the highest final-window accuracy; Banditron's descriptive paired advantage over NB2 includes zero. The supplement separately reports exploratory micro accuracy and macro recall for every method, with no additional tests or tuning.

V4's primary default-scale irregular comparison gives **919.27 less expected pseudo-regret (22.36%)**, paired 95% bootstrap interval **[815.17, 1,036.06]**, and **20/20 seed wins** versus matched original-NB2 updates. Matched NB2 uses the extension learning rates and exploration, not the original paper's historical settings. UNW beats it in every seed of each of six tasks.

The baseline limits are substantive: **LinUCB wins five of six V4 task comparisons**. On changing CoverType, **UNW makes 5.73% more mistakes than marginal IPS**, losing all twenty pairs. Synthetic pseudo-regret and CoverType classification mistakes are different endpoints and are never pooled. See the [complete V4 results](../docs/extension_v4_results.md).

V5 reduces the bank from 15 members / 79,821 reward weights to three members / 11,025 weights. Its observed aggregate mean regret is 4.44% lower, but only 8/10 seed clusters improve and **sign p = .109375**, so the predeclared composite support rule fails. Lower elapsed time is descriptive under shared-host execution, not a guaranteed speedup. Neither noninferiority nor equivalence was tested. See the [V5 results](../docs/optimization_v5_results.md).

These totals exclude earlier V2 investigations, pilots, software demos and offline diagnostics. Unweighted regression and committee reduction are established ideas; the contribution is controlled evidence with explicit boundaries, not a new regret guarantee or general neural-bandit superiority.

## Install and run a compact check

Use Python 3.12 and the committed `uv.lock`. Install `uv` and confirm `uv --version` works in your shell before running the commands below. Run from the repository root. Initial dependency installation requires network access; the synthetic smoke itself is offline.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python scripts/reproduce_submission.py smoke --output runs/my_smoke --jobs 1
```

The smoke produces a verified report and `reproduction.json`; it does not reproduce the paper's full empirical results. Use a new output directory. For the independent PyTorch gradient oracle, use `uv sync --frozen --extra oracle` and `uv run --frozen --extra oracle pytest -q`. Online learners use NumPy float64 analytic gradients.

The recorded full pytest run passed **195 tests**. A separate reference-checker suite passed **36 deterministic acceptance/rejection checks**; these are checker fixtures, not completed reference experiments. See [the evidence map](../paper/EVIDENCE.md) for their records. Remote CI is manually dispatched; configured workflows are not evidence of an executed remote validation.

## Reproduce evidence or run fresh executions

- [V3 portable reproduction](../docs/SUBMISSION_REPRODUCTION.md) distinguishes archived 160-run confirmation reanalysis, a compact fresh smoke, and the provided full 360-run fresh route.
- [Follow-up reproduction](../docs/FOLLOWUP_REPRODUCTION.md) gives separate archived/fresh commands for V4, V5 and the historical reference. A repeat of a frozen experiment is not a new independent confirmation cohort.
- [Evidence export and verification](../docs/FOLLOWUP_EVIDENCE_EXPORT.md) explains complete-matrix gates, archive manifests, SHA-256 checks and reference shards.
- [Reference publication guide](../docs/reference_v4_publication.md) describes the final gate, source-accuracy comparisons, curves and separately labeled exploratory class-balance diagnostic.

Executed portability checks comprised a relocated four-run smoke and reanalysis of the 160 archived V3 confirmation runs, with Python audit guards denying original-project access except the installed `.venv`. Scientific tables matched; six LaTeX table files and curve data were byte-identical. A separate archived reanalysis of all 240 V5 runs reproduced eighteen analysis files byte-for-byte. This is **not a fresh rerun of all studies on a second machine**; the isolation is a Python process-level guard, not an operating-system sandbox.

Raw-evidence release destinations:

| Archive | Scope | Receipt / instructions |
|---|---|---|
| [V3 archive](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v3-raw-evidence.zip) | Original confirmation and supporting provenance; 1,424 files | [V3 guide](../docs/SUBMISSION_REPRODUCTION.md) |
| [V4 archive](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v4-extension-raw-evidence.zip) | All 600 direct-comparison runs | [Export receipt](../artifacts/followup_evidence_extension_export.json) |
| [V5 archive](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v5-optimization-raw-evidence.zip) | All 80 development + 160 confirmation runs | [Export receipt](../artifacts/followup_evidence_v5_export.json) |
| [Reference shards: release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) | All 100 reference runs, in ten method/condition ZIPs | [Export receipt](../artifacts/followup_evidence_reference_export.json) |

All thirteen raw archives have been exported locally and read back with hashes verified. Raw ZIPs are release assets, not Git blobs. The final output destination is `dist/submission-v1`, with tag `submission-v1` and this [release page](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1). The linked [release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) and [SHA-256 list](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/SHA256SUMS.txt) identify the complete package. These are destination links; availability depends on publication and permission to access the private repository. Confirm that each intended reviewer has accepted access and can download the pinned release. Older `dist/v3` source/LaTeX packages are historical, not the integrated submission.

## Build and review the submission

```powershell
./paper/build.ps1
./presentation/build.ps1
```

These commands typeset included assets without training. The main paper is `paper/main.tex`, the supplement is `paper/supplement.tex`, and the talk is `presentation/main.tex`. The supplement preserves detailed V3 methods/diagnostics and adds the separately labeled exploratory reference class-balance analysis. Follow-up assets have passed their complete-study extraction gates. `paper/validation_v5.json` binds the current 7/6/16-page structural checks; `artifacts/submission_visual_qa.json` is the all-page visual approval record required by the packager. Changed sources or PDFs require new checks.

Before publication, the standalone archives must pass fresh extracted compilation with matching normalized text and page renders. The release's [paper rebuild record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/paper_rebuild_validation.json), [presentation rebuild record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/presentation_rebuild_validation.json) and [remote-delivery record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/remote_delivery_validation.json), together with the release index, establish those final package and upload checks. Their required passing status is not inferred from the existence of a destination link. Intended-reviewer access and the user's editorial/metadata decisions remain separate.

The course package has completed experiments, code, a manuscript and a demo. Use the current validation records and reviewer-access check to assess delivery readiness. A stronger WWW research claim would additionally need stronger novelty, modern neural comparators, a tuned drift-aware linear baseline, and broader validation. No acceptance or compliance guarantee is implied.

## Implementation and research boundaries

The code includes NeuralBandit1/2, a documented NeuralBandit3 interpretation, conditional/marginal/normalized/unweighted updates, EXP3 and optional selector variants, LinUCB, discounted LinUCB, linear Thompson sampling and Banditron. Implemented methods are not automatically evaluated baselines in every study. No modern neural confidence/posterior baseline is implemented.

Learners receive only contexts and chosen-action rewards. Hidden means, unchosen rewards and change schedules remain evaluator-only. Preserve source, dependencies, frozen scripts/configurations and declared seeds during execution; use new output paths and never append seeds to rescue an exposed test. Whole seeds, not rounds or snapshots, are statistical replicates. Bootstrap intervals are unadjusted; Holm correction applies to each study's declared secondary sign-test family.

See the [reproduction contract](../docs/reproduction_contract.md), [interpretation/deviation record](../docs/deviations.md), [algorithm notes](../docs/algorithm_notes.md), and [original paper](https://arxiv.org/abs/1409.8191). CoverType attribution and preprocessing distinctions are in the [V4 plan](../docs/extension_v4_plan.md). Earlier exploratory work remains in the [V2 results](../docs/methodology_v2_results.md) and [V3 artifact map](../docs/v3_artifact_guide.md), rather than being mixed into current confirmatory totals.

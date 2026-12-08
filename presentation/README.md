# Final presentation and code walkthrough

**Current named talk — December 8, 2026:** The final PDF is
[submission/presentation.pdf](../submission/presentation.pdf), with Abhi Wadhwa
on the title slide and a December 14 presentation date. Build it together with
the paper using `python3 scripts/build_submission.py --output submission`.
The [walkthrough](../docs/CODE_WALKTHROUGH.md) accompanies the existing notes,
Q&A, and backup. The fresh six-run December 8 rehearsal passed all trace checks;
see [final validation](../submission/final_validation.json).
Anonymous PDFs and older checks below are preserved historical records.

## Earlier version records

The editable presentation is LaTeX Beamer. Author details remain unset by request. The complete deck contains sixteen frames, including five generated follow-up frames, and is designed for a 12--15 minute talk.

All scientific matrices are complete: **1,300 runs / 279.2 million rounds**, with the historical reference kept separate from V3–V5. The complete-study asset generator has run successfully. The canonical sixteen-slide PDF passes structural checks and visual review of every frame, including its explicit negative-reference conclusion. Standalone rebuilding and publication/access checks are established by the release records below. The current [readiness review](../paper/reviews/06_submission_readiness.md) assesses both completed adverse results and remaining research limitations. The latest software checks passed 195 pytest tests and Ruff; the independent reference checker also passed 36 acceptance/rejection fixtures and the complete 100-run audit.

Use [SPEAKER_NOTES.md](SPEAKER_NOTES.md) for timed remarks, the code trace and technical Q&A. [DEMO_BACKUP.md](DEMO_BACKUP.md) contains a small, verified rehearsal excerpt for use if the live command is interrupted.

The standalone talk archive includes `main.tex`, `generated/`, local `figures/`, speaker notes, the demonstration backup, and the compiled PDF. It can be compiled without the experiment source, raw checkpoints, or network access once Tectonic's TeX packages are cached. From this directory:

```powershell
./build.ps1
```

The build script creates `build`, compiles `main.tex`, and copies the result to `neuralbandit_presentation.pdf`. All figure references are local to this directory. Inspect the final PDF after generation; the automatic checks do not replace visual review.

## Generate the completed-study frames

This step requires the full matching project source and archived evidence, not just the standalone talk archive. From the project root, after all final study gates and `paper/followup_asset_manifest.json` exist:

```powershell
uv sync --frozen
uv run --frozen python presentation/make_assets.py
./presentation/build.ps1
```

The generator verifies the paper extraction manifest and every bound input, then rechecks the complete reference, direct-comparison, and committee-study receipt chains. It writes `generated/new_studies.tex`, copies the verified reference and initial-confirmation vector figures into local `figures/`, and records input/output hashes in `generated/asset_manifest.json`. No learners run and no statistical choices change.

It requires all 100 historical-reference runs, all 600 V4 direct-comparison runs, and the 80 development plus 160 confirmation V5 runs. These gates have passed and the generated frames exist. Missing, partial, or changed evidence causes refusal before a final follow-up slide file is created. The source retains a pending fallback for a checkout without generated frames; that fallback is not an acceptable final talk.

The five generated frames show the complete reference curves, the source-accuracy comparison, all six V4 task means, the V4 primary and limitations, and the V5 committee comparison. The V4 slide explicitly discloses the changing-CoverType counterexample even though its main table displays only NB2, UNW, and LinUCB: UNW incurs 5.73% more mistakes than M-IPS and loses all twenty paired seeds. This percentage uses M-IPS as the denominator. V5 states **"Predeclared superiority rule: not met"**, including 8/10 wins and sign-test p approximately .109; it makes no equivalence or noninferiority claim. Seed SD, paired confidence intervals, analytic references, pseudo-regret, and classification mistakes are labeled separately. No modern neural baseline or original offline-classifier regret is invented.

The historical reconstruction **did not recover the source neural advantage**: stationary final-100k accuracy is NB2 63.17% and NB3 62.23%, versus the rounded source 76% and 73%; LinUCB reaches 72.06% versus 72%. In the changing condition, distinguish Banditron's lowest mean cumulative mistakes from linear Thompson sampling's highest final-window accuracy. Banditron's descriptive paired advantage over NB2 includes zero. Reconstruction uncertainty prevents treating the discrepancy as a refutation of the source. The paper supplement separately reports exploratory micro accuracy and macro recall for all methods; these are not new confirmatory tests or a demonstrated explanation of the discrepancy.

The preparation checks can run before any study finishes:

```powershell
uv run --frozen python presentation/make_assets.py --self-test
```

These use temporary artificial fixtures, validate failure on missing gates and altered inputs, and check all five frame templates. They neither read partial study outcomes nor create final result slides.

## Suggested 13-minute talk

- 1 minute: contextual feedback and motivation.
- 2 minutes: original committee and identified reward-fitting gap.
- 2 minutes: update weights, target tradeoff and controlled design.
- 4 minutes: reproduction, direct comparisons, optimization and negative results.
- 2 minutes: mechanism diagnostics and their limits.
- 2 minutes: live code walkthrough, reproducibility and discussion.

The speaker should be able to explain why unweighted learning changes the objective, why normalization is a scale control, why the sign test is not a test of mean effect, and why a committee's disagreement is not automatically uncertainty calibration.

## Demo preparation

The scientific demo requires the full project repository, Python 3.12 and `uv` available on your shell PATH (`uv --version`). The standalone presentation archive is sufficient to deliver and rebuild the talk; it does not contain the research implementation or raw evidence.

From the project root:

```powershell
uv sync --frozen
uv run --frozen python presentation/demo.py
```

The demo automatically chooses a fresh timestamped output directory. A custom output must not exist:

```powershell
uv run --frozen python presentation/demo.py --output runs/presentation_demo_rehearsal
```

The default demo runs matched conditional NB2, full15 UNW and three-rate UNW on two demo seeds: six stationary 1,000-round runs. It checks complete run identities, matched worlds, all 6,000 trace rows and the observed update weights, then writes a descriptive per-seed preview with verified input/output hashes. It performs no significance testing or method ranking. It is not a drift experiment or a replacement for the paper's longer, independent cohorts.

The executed rehearsal at `runs/presentation_contribution_demo_verified_v2` passed; its `reproduction.json` records `status: completed`, `report_verified: true`, six runs and 6,000 rounds. The retained validation is `artifacts/presentation_demo_validation.json`. The raw local rehearsal directory is not assumed to exist in a fresh checkout; the compact [backup](DEMO_BACKUP.md) is included instead. Rehearse the command in the environment used for the presentation.

To verify an existing contribution demo without rerunning learners:

```powershell
uv run --frozen python presentation/demo.py --verify runs/presentation_contribution_demo_verified_v2
```

The earlier original/discounted four-run portability smoke remains available as `python presentation/demo.py --portable-smoke`. Its separate successful rehearsal is `runs/presentation_demo_verified`; it is not the default contribution demo and is not evidence for the six-run preview.

1. Install locked dependencies ahead of the presentation; do not use lecture time for downloads.
2. Open `src/neuralbandit/agents/neuralbandit.py`, `src/neuralbandit/agents/committee.py` and a candidate configuration.
3. Point out that the learner receives only context and the selected reward. Evaluator conditional means are kept outside the learner interface.
4. Run `presentation/demo.py` and inspect its reproduction receipt and generated report.
5. Keep a previously generated report ready as backup. A smoke demonstration proves the workflow runs, not the paper's full empirical claim.

## Questions to rehearse

- Why is the original conditional propensity different from marginal action propensity?
- Why can a biased supervised target improve finite-time policy performance?
- Could fixed exploration explain part of the remaining LinUCB gap?
- Which reproduction deviations are unavoidable, and which were chosen?
- What does the fixed-log replay establish, and what does it not establish?
- Which results generalize across random seeds, and which only concern this dataset or generator?
- What was measured for efficiency, and how was CPU contention handled?

Refer to the manuscript bibliography and `paper/EVIDENCE.md` for sources and study-specific provenance. New results are generated from completed evidence, never filled in from expectations.

## Release and reviewer access

The delivery destination is the private repository's [submission-v1 release](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1). The [standalone talk ZIP](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-presentation-latex.zip), [talk PDF](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit_presentation.pdf) and [release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) identify the intended deliverables. The [presentation rebuild record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/presentation_rebuild_validation.json) must establish fresh extracted compilation with matching normalized text and rendered pages; the [remote-delivery record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/remote_delivery_validation.json) must verify uploaded identity and assets. These records must pass before publication; links alone do not establish that the checks have happened. The index lists full source, paper files, checksums and all ten reference raw-evidence shards; the demo needs the full source and locked environment. Intended reviewers must accept repository access and be able to download the pinned release. Author/affiliation metadata remains deferred rather than inferred.

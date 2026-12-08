# Final course review — December 8, 2026

This review assesses the named course revision against the assignment text supplied by the user. It is an artifact and manuscript review, not an instructor grade, external peer review, or fresh execution of the entire scientific matrix. Earlier reviews remain historical; their pending statuses describe their own snapshots.

## Assessment

The final package contains a completed historical reconstruction attempt, a neural reward-update extension, direct original-mechanism comparisons, development and independent confirmation, factorial and committee-size ablations, fitting diagnostics, a limitations discussion, and a reproducible code project. The named paper uses ACM `sigconf` and has eight pages including references. The six-page supplement and sixteen-slide talk are separate. The root README now points to one canonical named package in `submission/`.

The technical contribution is a controlled empirical extension of NeuralBandit. Unweighted selected-action regression and reducing committee size are established ideas. The paper identifies the update change explicitly and makes no claim to invent either principle. This can support a substantial course project; the evidence does not establish a generally superior new bandit algorithm or conference-level novelty.

## Findings resolved in this revision

1. **Inconsistent current deliverable:** the repository contained an anonymous seven-page PDF and uncommitted named eight-page source. The current entry point is now the named eight-page paper, with matching editable sources, supplement, and named presentation. Archived PDF names and validation records are explicitly distinguished.
2. **Unclear assignment coverage:** `SUBMISSION.md` maps each supplied requirement to paper sections, code, analyses, and presentation content. It distinguishes a completed reproduction attempt from successful recovery of the original neural advantage.
3. **Build portability:** `scripts/build_submission.py` builds the paper, supplement and presentation using standard TeX/Poppler tools, checks document structure and fonts, and creates an editable standalone source archive. The extracted archive is compiled and compared separately in the final validation.
4. **Current machine verification:** the Python 3.12 lock installed on macOS. All 195 tests, including the optional PyTorch oracle, passed; Ruff passed. Separate reference-checker fixtures passed 36 checks. A new four-run smoke and six-run demonstration completed, including trace integrity checks.
5. **Claim clarity:** the introduction now enumerates the reconstruction, controlled update extension, and compression study. It preserves the established nature of the underlying regression update. The demo has an explicit five-minute code walkthrough and existing timed notes/backup.
6. **Numerical review:** the new independent compact-table audit imports no project analysis helpers. It checks 860 archived per-seed rows, 39 paired contrasts, all 37 secondary Holm corrections, group means/SDs, and unchanged publication figure/table hashes. It reproduces the reported effects and adverse results. This is not another raw-checkpoint audit or an independent scientific replication.

## Scientific conclusions retained

- The historical neural advantage is not reproduced: stationary final-window NB2 accuracy is 63.17% versus the source's rounded 76%; LinUCB is 72.06% versus 72%. Reconstruction ambiguity prevents treating this as a refutation.
- On the separate matched-settings six-task study, UNW beats conditional NB2 in all twenty seeds of each task. The primary pseudo-regret reduction is 22.36%, absolute benefit 919.27, paired 95% interval [815.17, 1,036.06].
- LinUCB wins five of six comparisons. Changing CoverType reverses the UNW-versus-marginal-IPS advantage: UNW makes 5.73% more mistakes.
- Three members save 86.19% of trainable reward weights. The observed 4.44% regret reduction fails the frozen composite superiority rule (8/10 seed-cluster wins; sign p = .109375). No equivalence or noninferiority conclusion follows.
- The 1,300 runs / 279.2M rounds belong to completed historical scientific matrices. December 8 smoke/demo runs are software checks and are excluded from those totals.

## Remaining research and delivery limits

No modern neural confidence/posterior comparator is evaluated, and the main changing-stream comparison lacks a tuned forgetting linear baseline. There is no matched comprehensive development-only tuning budget, broad real-world evaluation, isolated hardware speed benchmark, or new regret theorem. Adding these would require new protocols and untouched evaluation cohorts. The controlled weighting extension and existing strong linear comparator satisfy substantive comparison needs within the course study, while limiting stronger research claims.

No separate instructor scoring rubric was provided. Full marks cannot be certified. The supplied paper deadline is December 1; final consolidation on December 8 cannot establish timely submission. The talk is prepared for December 14, but delivery and discussion must still be performed by the presenter.

The GitHub repository remains private. Only the owner was listed as a collaborator during this review. Upload verification establishes owner-authenticated availability; it cannot establish a grader's access. No invitations, messages, or course-portal submissions were sent. The final release and checklist make the artifact reviewable once access is arranged.

The executed final PDF checks, page inspection, source-package rebuild, software receipts, and numerical audit are bound by hashes in `submission/final_validation.json`. The published course-final release pins the source snapshot. The earlier `submission-v1` release continues to hold the raw scientific evidence in the same repository.

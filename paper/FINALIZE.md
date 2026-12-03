# Finalization checklist

The integrated manuscript is ready for substantive review, with the historical reference and V3–V5 evidence complete. The canonical PDFs pass structural checks at seven main-paper pages, six supplement pages and sixteen slides; all 29 pages passed visual review. Final package and upload checks are established by the release records below, which must pass before publication. This checklist does not promise WWW acceptance or treat ACM formatting as sufficient research novelty. Author and affiliation metadata remain deferred at the user's request.

## Completed scientific work to retain

- [x] V3 development and independent weighting confirmation: 360 runs / 7.2 million rounds, with normalized IPS and LinUCB controls.
- [x] V4 direct matched-original comparison, stronger nonlinearity and CoverType streams: 600 runs / 18 million rounds; independent audit passed.
- [x] V5 finite-grid committee study: 80 development + 160 confirmation runs / 4 million rounds; independent audit passed, including its unsupported superiority conclusion.
- [x] Historical reference: all 100 runs / 250 million rounds, final analysis and independent publication gate passed. The original neural advantage was not reproduced; this negative result is retained.
- [x] Completed study totals verified: **1,300 runs / 279.2 million rounds**, excluding earlier V2 work, diagnostics and software demos.
- [x] Recorded local full pytest suite: **195 passed**; separate reference-checker acceptance/rejection suite: **36 checks passed**.
- [x] Guarded relocated four-run smoke and 160-run archived V3 reanalysis; separate archived reanalysis of all 240 V5 runs. These do not establish a full fresh rerun on another machine.
- [x] All thirteen local raw-evidence ZIPs prepared and read back with hashes verified: V3, V4, V5 and ten reference shards. See [EVIDENCE.md](EVIDENCE.md) for scope, hashes and release destinations.
- [x] Complete reference publication assets and gated paper/talk assets generated; adverse source-accuracy outcome integrated. Perfect-label mistakes remain distinct from unavailable source-classifier regret.
- [x] Supplement includes the separately planned exploratory reference micro/macro diagnostic: all 100 runs and 700 class/seed cells, no new tests or tuning.
- [x] Canonical paper/supplement/talk builds and structural checks pass at 7/6/16 pages with no flagged overfull, missing or undefined content. All 29 pages passed visual review, including the revised negative-reference conclusion; `artifacts/submission_visual_qa.json` binds the reviewed bytes.

## Required release records

Before publication, verify the following records against the delivered bytes. Their destination links are not claims of passing status. The old V3 seven-page validation is not approval of the integrated release.

| Gate | Required record |
|---|---|
| All-page structural and visual approval | `paper/validation_v5.json` and `artifacts/submission_visual_qa.json`, including every paper, supplement and talk page |
| Standalone paper/supplement and talk extraction, compilation, text/render agreement | [paper rebuild](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/paper_rebuild_validation.json) and [presentation rebuild](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/presentation_rebuild_validation.json) |
| Exact source commit/tag, PDFs, standalone ZIPs, raw archives and checksums | [release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) and [SHA-256 list](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/SHA256SUMS.txt) |
| Uploaded identity and asset verification | [remote-delivery record](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/remote_delivery_validation.json) |

Package under `dist/submission-v1` and use the [submission-v1 release destination](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1). Preserve raw-evidence hashes; old `dist/v3` archives are not the integrated submission. Source or PDF changes invalidate prior checks and require rebuilding and renewed review.

## Author and reviewer handoff

- [ ] Verify all claims, equations and citations as the responsible authors. The bibliography uses Elys Allesiardo from the verified paper metadata, while the assignment gives Robin; do not silently substitute an unverified author name.
- [ ] Retain anonymous metadata for current review. When the user supplies author/affiliation details, update `metadata.tex` and the intended course/venue anonymity settings consistently, then recheck pagination. Add course/instructor information only if required.
- [ ] Verify instructor/reviewer access to the [private repository](https://github.com/abhi-wadhwa/neuralbandit-project) and required assets. A successful upload does not imply an unauthenticated reviewer can access them.
- [ ] Rehearse the live demo from the delivered source and inspect its receipt. Keep a previously generated report available as backup. A compact demo checks execution, not the full empirical claim.
- [ ] Check the actual course/venue rules for template, supplementary material, attribution and assistance disclosure. Coding agents assisted this project; the authors remain responsible for the submission.

## Conclusions that must not change during polishing

- **Historical reference:** NB2/NB3 stationary final-100k accuracy is **63.17%/62.23%**, below the source's rounded **76%/73%**; LinUCB reaches **72.06%** versus 72%. This completed reconstruction does not recover the neural advantage and does not refute the original result. Under changing labels, Banditron has the lowest mean cumulative mistakes, while linear Thompson sampling has the highest final-window accuracy. Banditron's descriptive paired advantage over NB2 includes zero. Macro recall remains exploratory and does not identify the cause of the reproduction discrepancy.
- **V3:** UNW improves over marginal IPS by 17.04% on irregular and 27.58% on stationary synthetic streams; this is a different cohort/comparator from V4.
- **V4:** the primary matched-original-NB2 improvement is **22.36%** (919.27 regret; interval [815.17, 1,036.06]; 20/20 wins). UNW beats matched NB2 across all six tasks. **LinUCB wins five of six**, and **UNW makes 5.73% more mistakes than M-IPS on changing CoverType**, with twenty paired losses.
- **V5:** the compact committee has **86.19% fewer trainable weights**, but its **4.44% lower observed mean regret does not meet the declared support rule: 8/10 wins, sign p = .109375**. No noninferiority/equivalence claim is supported. Shared-host timing is descriptive.
- Matched extension NB2 uses extension rates/exploration, not the source-reference settings. Synthetic pseudo-regret and CoverType mistakes are not pooled. Neither seed repetition on one dataset nor artificial label shifts establish broad real-world robustness.
- Study primaries and secondary families remain separate. V3/V4/V5 have 9/23/14 adjusted secondary sign tests; bootstrap intervals are unadjusted. A sign test is not a test of the mean effect. Do not append exposed seeds until a test passes.
- Fixed-epsilon expected regret is not a lower bound on every realized trajectory. The logged greedy-to-uniform exploration cost is not the oracle floor. Saturation/MSE reductions and fixed-feedback fitting do not establish calibrated uncertainty or an isolated causal mechanism.

## Further research for a stronger WWW submission

These are substantive research limitations, distinct from completing the course package. They should remain visible even after every delivery checkbox is complete.

- **Baseline coverage:** implement and fairly tune a modern neural confidence/posterior or linear–neural baseline; include a tuned forgetting/drift-aware linear control. Ordinary LinUCB retains its full history, and implemented discounted LinUCB is not automatically an evaluated V4/V5 comparator.
- **Novelty:** unweighted selected-action regression and smaller committees are established ideas. The current contribution is a controlled empirical account and a parameter-efficiency candidate, not a new principle or regret guarantee.
- **Generality:** evaluate additional datasets, horizons and justified exploration/optimization settings with declared budgets. V4 already addresses stronger nonlinearity and one real dataset; those gaps should no longer be described as wholly untested.
- **Mechanism and efficiency:** distinguish changes in fitted projections, gradient distributions, selector behavior and collected data. Isolated hardware measurements would be needed for stronger speed claims. Repeated fixed-log fitting is not a validated online replay algorithm.
- **Additional confirmation:** any new architecture, larger efficiency confirmation, noninferiority margin or new hypothesis needs a separate declared design and untouched seeds. Preserve the completed studies and their negative outcomes.

Use [EVIDENCE.md](EVIDENCE.md) and [the current readiness review](reviews/06_submission_readiness.md) during revisions. Final claims should describe the evidence achieved, not the acceptance outcome hoped for.

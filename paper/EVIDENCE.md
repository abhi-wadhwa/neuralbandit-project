# Manuscript evidence map

This map describes the completed historical reference and V3/V4/V5 manuscript as of 3 December 2026. All paths in code formatting are relative to the repository root. Every declared scientific matrix has passed its independent completion checks. The integrated PDFs pass structural checks at 7/6/16 pages, and all 29 pages passed visual review. Visual approval, standalone rebuilding and remote delivery are documented by their separate versioned records below. Table numbers may move during typesetting, so this map uses study and asset names.

## Completed cohorts and boundaries

| Cohort | Matrix | Runs | Online rounds | Use |
|---|---|---:|---:|---|
| V3 development | 10 methods × 2 tasks × 10 seeds × 20,000 rounds | 200 | 4,000,000 | Select reward-fitting candidate |
| V3 confirmation | 4 methods × 2 tasks × 20 seeds × 20,000 rounds | 160 | 3,200,000 | Independent weighting confirmation |
| V4 synthetic | 5 methods × 4 tasks × 20 seeds × 20,000 rounds | 400 | 8,000,000 | Direct matched-original comparison; scale/drift crossing |
| V4 CoverType | 5 methods × 2 tasks × 20 seeds × 50,000 rounds | 200 | 10,000,000 | Real-dataset classification streams |
| V5 development | 4 banks × 4 tasks × 5 seeds × 10,000 rounds | 80 | 800,000 | Select compact committee |
| V5 confirmation | 4 methods × 4 tasks × 10 seeds × 20,000 rounds | 160 | 3,200,000 | Independent compact-committee confirmation |
| Reference | 5 methods × 2 conditions × 10 seeds × 2,500,000 rounds | 100 | 250,000,000 | Completed reconstruction; original neural advantage not reproduced |
| **Completed total** | **Reference + V3 + V4 + V5** | **1,300** | **279,200,000** | **Separate analyses; never pooled** |

The arithmetic is `100 + 360 + 600 + 240 = 1,300` and `250M + 7.2M + 18M + 4M = 279.2M`. Earlier V2 runs, pilots, compact software demos and offline diagnostics are excluded. The reference is a separate historical-settings study, not another V4/V5 confirmation cohort.

The shared frozen V3–V5 scientific source fingerprint is:

```text
d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653
```

This does not claim that every earlier diagnostic used the same source. The privileged capacity probe predates the freeze; its historical dependency is recorded in `docs/v3_environment_audit.md`. Reference execution separately records an acceleration amendment and exact-state continuation checks; those records do not establish bitwise identity on every platform.

## Claim-to-evidence map

| Claim or manuscript item | Authoritative evidence | Publication asset / location |
|---|---|---|
| V3 complete factorial and selected UNW candidate | `artifacts/development_v3_analysis/method_means.csv`, `selection.json`; `artifacts/v3_confirmation_plan.json` | `paper/generated/development_rows.tex`; detailed supplement |
| V3 irregular primary 654.44 / 17.04% and stationary 733.85 / 27.58% benefit over M-IPS | `artifacts/confirmation_v3_analysis/paired_comparisons.csv` | `paper/sections/results.tex`, `paper/generated/paired_rows.tex` |
| V3 endpoint means/SD, elapsed time and diagnostics | `artifacts/confirmation_v3_analysis/method_means.csv` | `confirmation_rows.tex`, `diagnostic_rows.tex` under `paper/generated/` |
| V3 learning curves | The 160 original checkpoints named in `artifacts/confirmation_v3_analysis/per_seed.csv` | `paper/generated/curve_data.csv`, `paper/figures/confirmation_curves.pdf` |
| V4 all six tasks and five controls | `artifacts/extension_v4_analysis/method_means.csv`, `per_seed.csv` | `paper/generated/extension_v4_rows.tex`, `paper/sections/direct_results.tex` |
| V4 primary 919.27 / 22.36%, interval [815.17, 1,036.06], 20/20 wins | `artifacts/extension_v4_analysis/paired_comparisons.csv`, `analysis.json` | `extension_v4_primary.tex`, `extension_v4_effect_rows.tex` under `paper/generated/` |
| UNW beats matched NB2 on all six tasks; LinUCB wins five of six; UNW makes 5.73% more mistakes than M-IPS on changing CoverType | Same V4 paired table, including all 24 comparisons | Main abstract/direct-results/discussion; V4 talk disclosure |
| V4 complete verification | `artifacts/extension_v4_validation.json` | 600 runs, 30 mean/SD groups, 24 contrasts, 23 secondary tests and 3,600 raw-input hashes checked |
| V4 trajectories | `artifacts/extension_v4_analysis/curve_data.csv` | `curves.pdf`, `curves.png` in the same directory; bands are ±1 sample SD |
| V5 selected three-rate committee | `artifacts/optimization_v5_development_analysis/selection.json`; `artifacts/optimization_v5_confirmation_plan.json` | `paper/sections/method.tex`, committee-size results |
| V5 primary 142.63 / 4.44%, interval [14.66, 250.05], 8/10 wins, p = .109375; support not met | `artifacts/optimization_v5_confirmation_analysis/paired_comparisons.csv`, `review.json` | Main abstract/results/discussion |
| V5 79,821 → 11,025 reward weights, 86.19% reduction; descriptive elapsed time | `artifacts/optimization_v5_confirmation_analysis/method_means.csv`; `docs/optimization_v5_plan.md` | `paper/generated/optimization_v5_rows.tex` |
| V5 independent verification | `artifacts/optimization_v5_verification.json` | 160 confirmation runs, 15 contrasts and 14 Holm adjustments checked |
| Fixed-feedback fitting and ten-pass follow-up | `artifacts/v3_replay_analysis/`, `artifacts/v3_replay_budget/`; declared/exploratory scope in their plans | `paper/generated/replay_rows.tex`; diagnostics sections |
| Update tails, weight dispersion and initial geometry | `artifacts/v3_replay_diagnostics/`, `artifacts/v3_initial_step_geometry/` | Main/supplement diagnostic prose; descriptive, not extra online replicates |
| Privileged capacity and symmetry argument | `artifacts/v3_environment_diagnostics_mse/`; `docs/v3_environment_audit.md`, `docs/v3_theory_audit.md` | Detailed supplement; not an online bandit or regret guarantee |
| Historical stationary accuracy: NB2 63.17%, NB3 62.23%, versus source 76%/73%; LinUCB 72.06% versus 72% | `artifacts/reference_v4_analysis/method_means.csv`, `artifacts/reference_v4_publication/source_accuracy_comparison.csv` | `paper/generated/reference_v4_rows.tex`, `paper/sections/reference_results.tex` |
| Reference complete trajectories, changing-label endpoints and descriptive contrasts | `artifacts/reference_v4_analysis/`; `artifacts/reference_v4_publication/manifest.json` | `paper/figures/reference_v4_curves.pdf`; bands are seed SD, uniform reference is analytic expectation |
| Reference exploratory class-balance diagnostic | `artifacts/reference_v4_class_balance/`; 100 runs, 700 class/seed cells, final 100k window, zero tests | `paper/generated/reference_v4_class_balance_rows.tex`, `paper/supplement_sections/reference_class_balance.tex` |

V3 numerical assets are extracted by `paper/make_assets.py` into `paper/asset_manifest.json`. The final combined follow-up extraction is owned by `paper/make_followup_assets.py` and `paper/followup_asset_manifest.json`; it requires completed reference/V4/V5 gates. Presentation extraction rechecks that chain. A manifest certifies its recorded inputs/outputs, not every sentence or later manual edit.

## Inferential and theoretical boundaries

V3, V4 and V5 have separate primaries and secondary sign-test families of **9, 23 and 14**, respectively. V4's primary is default-scale irregular matched-NB2-minus-UNW regret. V5's primary averages four dependent task outcomes within each of ten seed clusters, not forty independent replicates. Bootstrap intervals are unadjusted; Holm correction applies to the declared secondary sign tests. The sign test concerns sign balance, while the bootstrap interval concerns a mean effect. V5's positive interval therefore does not overturn its failed composite rule.

V4 matches original NB2's conditional-update mechanism at the extension rates/exploration; it is not the historical reference setting. CoverType's endpoint is perfect-label mistakes, not the source paper's unavailable offline-classifier regret. Its twenty seeds randomize one dataset, not twenty independent datasets. Label shifts are artificial. Synthetic scale and drift are crossed settings, but regime changes also change the nonlinear coefficient.

The reference did not recover the reported neural advantage. Its disclosed reconstruction choices and unavailable source code/predictions prevent identifying a single cause or refuting the source result. In the changing condition, Banditron has the lowest mean cumulative mistakes, but its descriptive paired advantage over NB2 includes zero; linear Thompson sampling has the highest final-window accuracy. Do not substitute either endpoint for the other. Reference descriptive intervals are outside the V3/V4/V5 testing families. The supplement's exploratory macro recall gives classes equal weight; micro accuracy weights their observed frequencies. Their difference does not identify a cause or establish that rebalancing would fix the reference discrepancy. This diagnostic was declared after execution began, before class-specific results were inspected.

The fixed-epsilon expected-regret lower bound is conditional on history/context and averages over action randomization. It is different from the logged `exploration_cost = epsilon * (greedy_reward - uniform_reward)`. No measured oracle-floor analysis is claimed. Normalization, saturation and prediction-MSE diagnostics do not isolate a causal mechanism or establish calibrated uncertainty. V5 parameter reduction is exact; elapsed time is a shared-host observation and parameter count is not resident memory.

## Validation actually executed

| Check | Record | What it establishes |
|---|---|---|
| Full pytest: **195 passed** | `artifacts/submission_final_test_validation.json`; output `artifacts/validation/submission_final_pytest.txt` | Latest local software/mathematical/integration tests; Ruff also passed on the recorded source bytes; scientific and layout gates remain separate |
| Separate reference checker: **36 checks passed** | `artifacts/reference_v4_independent_checker_tests_v7.json` | Acceptance/rejection fixtures and provenance checks; not completed reference outcomes |
| Presentation contribution demo: **6 runs / 6,000 rounds** | `artifacts/presentation_demo_validation.json`; `presentation/DEMO_BACKUP.md` | Executed software walkthrough with trace and hash checks; excluded from every research cohort and inferential claim |
| Guarded relocated V3 smoke + archived reanalysis | `artifacts/submission_portability_v4_final.json` | Four fresh smoke runs; 160 archived confirmation runs reanalysed; scientific tables agree; six LaTeX tables plus curve CSV byte-identical |
| Archived V5 reanalysis | `artifacts/followup_reproduction_review.json` | All 80 development + 160 confirmation observations reanalysed; eighteen analysis files byte-identical |
| V4 independent raw-summary/statistical audit | `artifacts/extension_v4_validation.json` | Complete coverage, hashes, numerical comparisons, exact signs and Holm agreement |
| V5 independent statistical audit | `artifacts/optimization_v5_verification.json` | Raw-summary/parameter checks and all fifteen contrasts |
| Complete reference independent audit | `artifacts/reference_v4_independent_validation.json` | All 100 runs/checkpoints, 250M rounds, sixteen contrasts, 25,000 curve points and execution provenance; numerical discrepancy zero |
| Current submission-readiness review | `paper/reviews/06_submission_readiness.md` | Completed adverse reference result, displayed V3–V5 claims, prior review resolution and remaining limitations |
| Integrated PDF structural check | `paper/validation_v5.json` | Seven main-paper pages, six supplement pages, sixteen slides; no flagged overfull, missing or undefined content |
| All-page PDF visual review | `artifacts/submission_visual_qa.json` | All 29 pages passed; current PDF, render and source hashes bound |

The all-page visual approval required by packaging is `artifacts/submission_visual_qa.json`, bound to current PDFs, rendered pages and typesetting sources. Standalone rebuilding and remote delivery have separate release records: [paper rebuild](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/paper_rebuild_validation.json), [presentation rebuild](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/presentation_rebuild_validation.json) and [remote delivery](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/remote_delivery_validation.json). Passing rebuild records must establish matching normalized PDF text and page renders from fresh extractions; the remote record must verify uploaded commit/tag and assets. These checks are required before publication, and are not counted as already executed solely because their destination URLs appear here.

The relocation guard denies original-project Python reads/enumeration except `.venv`; it is not an OS sandbox and reuses installed dependencies. V5 archived reanalysis was in the same workspace. **No full fresh V3–V5/reference rerun on a second machine is claimed.** Provided reproduction routes and configured CI are not additional executed experiments. The old `paper/validation.json` certifies the earlier V3 PDF/package, not the final integrated build.

## Raw-evidence release destinations

| Archive destination | Size | SHA-256 |
|---|---:|---|
| [V3 original evidence](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v3-raw-evidence.zip) | 425,384,569 bytes | `e82676023648d754c69613d28fd9b26cdacfa170060b31c763c046fbab603c09` |
| [V4 all 600 runs](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v4-extension-raw-evidence.zip) | 815,401,221 bytes | `67c23d7594752da9ec04fac5b8023683600e7745c4961d4cf9c84f951a79083e` |
| [V5 all 240 runs](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/neuralbandit-v5-optimization-raw-evidence.zip) | 116,272,510 bytes | `e65d87a4946ecf786c190fbb34400764fc826abf551933c0f5a5a327d5630ee1` |
| [Reference: ten shards in release index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) | 395,397,829 bytes total | Individual hashes in the index and `artifacts/followup_evidence_reference_export.json` |

V3's archive contains the original confirmation and supporting provenance; its 1,424-file scope is documented in `docs/SUBMISSION_REPRODUCTION.md`. V4, V5 and reference export receipts are `artifacts/followup_evidence_extension_export.json`, `artifacts/followup_evidence_v5_export.json` and `artifacts/followup_evidence_reference_export.json`. All thirteen raw archives were streamed and read back with payload hashes checked. Raw archives are release assets rather than Git blobs. The reference requires all ten method/condition shards; the release index avoids an incomplete hand-maintained download list.

The final output destination is `dist/submission-v1`, with tag `submission-v1` in the private [project repository](https://github.com/abhi-wadhwa/neuralbandit-project). The [release page](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1), [index](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) and [SHA-256 list](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/SHA256SUMS.txt) are delivery destinations; links alone do not establish publication or accessibility. The intended reviewer must accept private-repository access and be able to download the pinned release. Verify that separately from file integrity. Author metadata remains deferred and editable.

The reference gate, analysis, independent receipt and ten-shard streaming export have passed locally. Follow [the export guide](../docs/FOLLOWUP_EVIDENCE_EXPORT.md) and [reproduction guide](../docs/FOLLOWUP_REPRODUCTION.md); extract matching verified raw archives into the source root without changing scientific provenance. Dataset/source-paper caches are separately acquired and checksummed. The release index and separate rebuild/delivery records identify the checked document packages and actual published identity.

The bibliography is `paper/references.bib`. The original method and interpretation choices are documented in `docs/reproduction_contract.md`; CoverType attribution is Jock Blackard (1998), UCI, DOI 10.24432/C50K5N, as recorded in `docs/extension_v4_plan.md`. External sources support context and methods; the numerical results above come from the project's declared studies.

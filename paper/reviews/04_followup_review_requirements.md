# Review 4: follow-up integration and evidence release

Internal independent review, December 3, 2026. This is a manuscript and release-readiness review, not an external decision or a new numerical grade. It examines the current `paper/sections/`, the reference V4 contract and publication gate, the direct-comparison V4 plan, and the completed V5 development/confirmation study. No scientific source, frozen protocol, paper section, or running experiment was changed by this review. Findings about manuscript wording describe that snapshot; close them against the integrated paper rather than reverting concurrent edits. Sizes below are a live snapshot at approximately 08:25 UTC, before concurrent manuscript integration; a completed release must obtain its own final inventory.

## Current conclusion

The follow-ups can address the previous review's missing original-method comparison, benchmark execution, and efficiency exploration, but the paper has not integrated that evidence yet. At this review snapshot, the reference has **2 completed runs out of 100**, the direct-comparison V4 analysis directory is not yet present, and V5 confirmation is complete and independently checked. A runnable benchmark or a partial run is not a completed reproduction. A completed benchmark is not automatically numerical agreement with the source.

The key available new result is mixed: the selected three-rate committee reduces mean aggregate confirmation regret by **142.634 (4.44%)**, with unadjusted paired 95% bootstrap interval **[14.656, 250.055]**, but wins **8/10** seed clusters and has exact two-sided sign **p = .109375**. It **fails its frozen support rule**. This is not a contradiction: the bootstrap mean interval and sign test address different questions. Report a lower observed mean and inconclusive superiority under the declared rule. Neither equivalence nor noninferiority was tested.

Its architectural reduction is exact: **79,821 to 11,025 trainable reward parameters (86.19% fewer)** and **15 to 3 members (80% fewer)**. Shared-host mean seconds, 7.928 versus 2.954, describe this execution; they do not establish an isolated throughput or memory improvement. LinUCB still has lower mean regret on all four V5 tasks. `artifacts/optimization_v5_verification.json` independently verifies the 160 confirmation observations, 15 comparisons, and 14 secondary Holm tests from the exported evidence; its largest numerical discrepancy is approximately 5.0e-11.

## Required integration checks

| ID | Priority / location | Concrete correction and acceptance criterion |
|---|---|---|
| F1 | Blocking; abstract, background, reference results | After all reference runs and checks finish, state **completed reference reproduction attempt under disclosed interpretations**. Separately compare the numerical results and ranking with the source. Until then retain the incomplete qualification. Require `reference_v4_independent_validation.json` to say `passed`, `publication_gate_passed: true`, 100 completed runs and 250,000,000 observed rounds, with current input hashes, before final reference figures or completion claims. |
| F2 | Blocking; design and direct comparison results | Integrate the completed, independently verified direct-comparison V4 output when available. Its primary contrast is matched conditional NB2 minus UNW on default-scale irregular synthetic data. It directly addresses the earlier missing comparison, but **does not test UNW versus historical NB2 at historical parameters**. Retain all six tasks and all five methods, including negative results. Do not chain V2/V3 percentage gains into a new direct effect. |
| F3 | Major; abstract, results, discussion | Add V5 as a separate efficiency follow-up with the failed support rule explicitly visible. A suitable sentence is: “A three-member committee uses 86.2% fewer reward parameters and has lower observed aggregate regret, but its ten-seed confirmation does not satisfy our prespecified superiority rule.” Do not call it a confirmed performance winner, an equivalent substitute, or a universally better final algorithm. |
| F4 | Major; method and algorithm | Generalize `M = 15` in the policy definition to an arbitrary declared bank size, then state which studies use 15 or 3. The current algorithm's weighting-choice line omits conditional NB2; include its actual selected-model conditional propensity or explicitly label the displayed algorithm as the extension subset. Explain NB3's per-action selectors separately: the single-selector NB2 pseudocode does not describe NB3. |
| F5 | Major; design and conclusions | Replace global “all new neural cells use 15 members,” “we use d=20 and T=20,000,” “all studies are synthetic,” and “LinUCB wins every confirmation seed” with study-qualified statements. The last claim is supported for the V3 cohort, not automatically for every later cohort. The current 360 runs / 7.2M rounds describes V3 only. Do not add incomplete reference rounds to a completed-study total. |
| F6 | Major; discussion | Remove the stale assertions that direct matched NB2, stronger nonlinearity, and real-data extension comparisons are absent **only after V4 completes its gate**. Keep the genuine gaps: no modern neural confidence/posterior baseline, no real recommendation deployment, no comprehensive matched tuning, no calibrated uncertainty or new regret guarantee. CoverType is real classification data converted to bandit feedback, not production Web traffic. |
| F7 | Major; statistics and captions | Distinguish V3's 20 pairs / 9 secondary tests, direct V4's 20 pairs / 23 secondary tests, and V5's **10 independent seed clusters**, each containing four dependent tasks / 14 secondary tests. V5 has 40 task-specific outcomes per method, not 40 independent replicates for its aggregate. Mean plus/minus seed SD is not a confidence interval. Secondary bootstrap intervals remain unadjusted even when sign-test p-values receive Holm correction. |
| F8 | Blocking for delivery; reproducibility | Replace the historical “160 tests / 2169 files” as an unqualified final-release guarantee with dated, scoped receipts. Link one exact commit/tag, dependency lock, evidence manifest, data-fetch instructions, final paper source/PDF, and portable verification route. Existing frozen absolute-path evidence must be mapped without silently regenerating provenance. Test from another root with the original workspace unavailable. No metadata question needs reopening: authorship was explicitly deferred. |

The earlier wording fixes about sparse extreme saturation, prediction MSE, and parity versus optimization are already present in the current text. Preserve them. The expanded weighting/misspecification related work is also present; avoid replacing it with an unsupported novelty claim.

## Comparison contract the reader must be able to recover

One compact settings table should distinguish the following cohorts. Exact grids and resolved configuration hashes can live in the artifact; the differences that affect interpretation belong in the paper.

| Cohort | Data, horizon, replication | Neural setting | Comparator and interpretation |
|---|---|---|---|
| Historical reference V4 | CoverType; stationary and circular label drift every 500k; 2.5M rounds; ten seeds per condition; 100 runs | 94 binary features; 15 members; widths 1,5,25,50,100; rates .01,.1,1; epsilon .005; gamma .1 | NB2, NB3, Banditron, disjoint LinUCB, linear CTS. Reference LinUCB has no appended intercept. Fixed baseline choices fill source omissions; they are not asserted to reproduce unavailable author code. |
| V3 development / confirmation | Two synthetic families, 20 dimensions, 20k rounds; ten development / twenty confirmation seeds | 15 members; rates .001,.01,.1; epsilon .05; gamma .1 | Development factorial selects UNW; confirmation compares M-IPS, N-IPS, UNW, and LinUCB with intercept. Its original-NB2 contrast is absent by design. |
| Direct V4 synthetic | Stationary/irregular crossed with nonlinear scales 1/4; 20k rounds; twenty new seeds; 400 runs | Same extension bank, exploration, loss and selector; conditional NB2, M-IPS, N-IPS, UNW | Matched original **mechanism** versus interventions. LinUCB uses intercept, alpha 1, regularization 1 and a different exploration policy. |
| Direct V4 CoverType | 50k rounds; stationary / changes every 10k; twenty new seeds; 200 runs | Same five methods as direct V4 synthetic | Fixed 10% calibration partition excluded from stream, unlike all-context reference fitting. Classification mistakes, not synthetic pseudo-regret or source-classifier regret. |
| V5 development / confirmation | Four synthetic tasks; five seeds at 10k for development / ten seed clusters at 20k for confirmation; 80 / 160 runs | Full15 anchor versus declared smaller banks; three-rate winner is width25 with .001,.01,.1 | Confirmation includes full15 UNW, selected three-rate UNW, matched conditional NB2 and LinUCB. Bank changes also alter initialization draws and subsequent feedback. |

Additional scope checks:

- The reference's all-context quantile fitting is an explicit transductive interpretation. The source does not uniquely specify that fitting scope, bias handling, tie-breaking, NB3 credit detail, baseline parameters, or every RNG choice. Numerical disagreement may arise from those choices; it is not evidence of an error in the source paper by itself.
- The 2.5M source horizon is inferred from the plotted endpoint. Do not call it an explicitly stated textual horizon merely because the configuration field is named `reference_horizon_verified`.
- Source stationary final-window accuracies are approximately **76%, 73%, 72%, 73%, 57%** for NB2, NB3, LinUCB, CTS, Banditron respectively. The 100k-round wording is explicit in the Banditron clause; applying the same window to the neighboring reported accuracies is a contextual interpretation. Report these rounded source figures and reproduced mean/SD in consistent percentage units; report differences in **percentage points**. Do not fabricate original drift accuracy numbers or source error bars.
- The source's offline classifier predictions are unavailable. Our cumulative mistakes are exactly `t - cumulative_reward`; `.93*t - cumulative_reward` is only a published-accuracy reference proxy, not reconstructed classifier regret. The analytic random-action expectation is `(6/7)*t` with no simulated-seed variance band. It is a separately labeled reference, not a sixth completed learner cohort.
- A completed execution, matching the source's qualitative ranking, and agreement with its reported rounded values are three separate findings. There was no predeclared numerical-equivalence margin; do not choose one after outcomes. Show discrepancies explicitly and discuss them without retuning the frozen reference.
- Synthetic scale multiplies `.25` in even regimes and `1` in odd regimes. Stationary high scale has coefficient 1; irregular high alternates 1/4. This is a useful broader test, but “high nonlinearity” does not mean one constant regime difficulty or a guaranteed neural advantage.
- CoverType seeds randomize order/start and learner behavior on the same fixed dataset. Their intervals do not estimate uncertainty across independent real datasets.
- V5 bank effects are total algorithm effects, not isolated removal of fixed trained members. The single-model and three-width controls belong to development, not the selected candidate's confirmation. Do not silently imply all candidates were confirmed. Parameter counts exclude selector state, nontrainable zero bias storage and transient buffers; LinUCB's listed 147 coefficients exclude covariance state.

## Eight-page editing plan

Target eight pages **including references** unless the actual course specification clearly allows otherwise. This is a space allocation, not permission to shrink fonts or omit adverse results:

| Material | Approximate pages |
|---|---:|
| Abstract, problem, research question and contributions | .75 |
| Related work and original reproduction contract | .75 |
| Policy, weighting targets, algorithm and key representation result | 1.25 |
| Cohort/settings table and inferential rules | .75 |
| Reference, direct V4, V3 anchor and V5 results | 2.25 |
| Fixed-feedback diagnostic and limits of mechanism attribution | .75 |
| Discussion, limitations and reproducibility | .75 |
| References | .75 |
| **Total** | **8.00** |

Use the reference two-panel vector curve plus a compact source-accuracy table; use a concise six-task direct-V4 result table/figure; give V5 one compact row/table with the unsupported primary decision. V3 can retain its primary effect and key scale control without repeating two wide result tables and the full figure. Move the full earlier-estimator table, verbose per-seed comparisons, redundant runtime columns, and long diagnostic details to the companion artifact. Do not remove the full planned outcomes from the released evidence. Keep the most consequential method settings, failure cases, direct comparison, and inferential decision in the main paper.

After integration, rebuild and visually inspect all eight pages for readable labels, table collisions, cropped graphics, missing references and floating objects that detach captions from claims. Check each rounded number against its own cohort's CSV. The reference publication script already produces PDF/PNG, source comparison rows, captions and input hashes after its strict gate; inspect the actual final figure before using it. The class-balanced reference diagnostic is feasible and planned as exploratory, but is not yet an evaluated result and must not replace the frozen accuracy endpoint.

## Raw evidence size and release strategy

The latest checkpoint stores two float64 vectors (binary rewards and mistakes), so full reference trajectories alone require

`250,000,000 rounds * 2 arrays * 8 bytes = 4,000,000,000 bytes = 3.725 GiB`.

A completed 2.5M-round checkpoint measured **43,035,234 bytes**: exactly 40,000,000 bytes of these traces and 3,035,234 bytes of learner/evaluator/metadata state. The second completed checkpoint measured 43,035,175 bytes. Thus a planning budget of approximately **4.2 GB** for all final reference checkpoints and ordinary logs is reasonable; the final manifest, not this extrapolation, determines the released size. Do not multiply by every checkpoint interval: current runs retain the latest checkpoint, not 25 permanent copies of it. Archiving every intermediate snapshot would be a different, much larger storage commitment.

One in-memory, single-worker `zlib` level 1 compression probe on the first completed checkpoint produced **5,409,341 bytes (12.57% of original)** in approximately 0.223 seconds. No archive was written and no learner ran. This demonstrates that compression is worthwhile, not that every method or the complete release will have the same ratio. Binary outcome traces compress strongly; dense model/covariance state varies by method. Preserve and checksum the exact original checkpoint bytes when packaging.

Other measured local sizes at the snapshot:

| Evidence | Bytes | Scope |
|---|---:|---|
| V3 development raw directory | 339,886,584 | Completed |
| V3 confirmation raw directory | 238,488,824 | Completed |
| V5 development raw directory | 38,652,232 | Completed |
| V5 confirmation raw directory | 133,627,766 | Completed |
| Direct V4 raw directory | 590,010,345 | Still growing; not a final size |
| CoverType archive plus prepared cache | 24,439,081 | Three files |
| Existing V3 project ZIP | 28,406,626 | Historical package, not the final combined release |

There was approximately 691.7 GB free on the current volume. Local capacity is adequate for the reference and a staged compressed copy. Allow roughly 10–20 GB of temporary headroom for the combined evidence and extraction verification rather than creating multiple uncompressed duplicate trees.

Recommended package layers:

1. **Git repository:** source, lockfile, configurations, frozen plans, compact per-seed CSVs, independent-check receipts, figure/table sources, paper source/PDF and release index. Include an explicit list of which raw files are external. Do not commit multi-GB checkpoint histories even though individual current checkpoints are below GitHub's ordinary per-file ceiling. GitHub warns above 50 MiB and blocks ordinary Git files above 100 MiB; it recommends keeping repositories small. [GitHub large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
2. **Compressed raw reference release assets:** ten shards, one per method and condition, each containing all ten final seeds with their original relative paths, final checkpoint, summary, metrics, diagnostics, manifest, resolved configuration and execution provenance where applicable. Each shard is roughly 0.4–0.45 GB before compression at the measured sizes, comfortably under the 2 GiB-per-asset limit. GitHub permits up to 1000 assets per release and documents no aggregate release-size or bandwidth limit. [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
3. **Other evidence assets:** separate completed V3, direct V4, V5 and diagnostic archives, split if necessary. Supply one top-level manifest with commit/tag, archive hashes and byte sizes, every extracted file's SHA-256, cohort counts, science/config/data/execution provenance hashes, extraction layout, and verification commands. Existing portability machinery must be applied to the original recorded bytes; do not re-freeze historical evidence merely to make paths convenient.
4. **Data acquisition:** retain official CoverType attribution, acquisition command, archive/cache hashes and preprocessing metadata. Fetching and verifying the 24.4 MB data artifacts is practical; shipping a cache is optional if its provenance and license are retained. The source paper PDF is a cited input with a recorded hash, not newly authored project content.

The **minimum reviewer package** can expose compact evidence and reproducible scripts with raw archives available as release assets. It must not describe compact summaries alone as independently replayable raw evidence. A lightweight optional derivative could store correctness as `uint8` (250 MB total) or packed bits (31.25 MB), omit the mathematically redundant mistakes vector and preserve a mapping to original hashes. That would require separate reconstruction/equivalence checks and would not contain resumable learner state; it is not a substitute for retaining the original checkpoints. No derivative or large archive has been generated for this review.

Package only after the final independent gates pass. Never archive a changing checkpoint tree and present it as immutable final evidence. Then extract into an unrelated directory, verify file hashes, run the portable independent reanalysis and paper build, and record that receipt before assigning the final release label. The completed reference publication commands are documented in `docs/reference_v4_publication.md`; do not run a second experimental coordinator against the live output.

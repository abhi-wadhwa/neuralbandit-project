# Review 2: experimental methodology and statistical evidence

Reviewed December 2, 2026. This is an internal agent review, not an external peer-review decision. I inspected the manuscript, frozen designs, selected configurations, analyzer implementation and recorded confirmation tables. I did not train models, change the manuscript or modify any scientific evidence.

## Recommendation and provisional grade

**Not ready as a completed submission satisfying all stated assignment requirements.** It is a strong, transparent experimental investigation with a correctly supported narrow result, but it has not completed the requested original experimental reproduction. Its new confirmation also omits the original conditional-update NB2 method. These are substantive gaps, not formatting problems.

My assignment-weighted provisional grade is **72/100**, with substantial uncertainty because the instructor has not supplied numerical marking weights. I would rate the execution of the completed statistical comparison considerably higher, approximately **8.5/10**. An excellent failed reproduction can still deserve a strong grade; here the central reference experiment has not been performed, rather than having been performed and failed.

| Criterion | Weight | Provisional points | Reason |
|---|---:|---:|---|
| Original implementation and experimental reproduction | 25 | 12 | Explicit implementation contract and earlier original-method results; main source benchmark remains unexecuted |
| Meaningful extension and its motivation | 20 | 14 | Interpretable, confirmed weighting intervention; limited novelty and no direct new original-versus-extension contrast |
| Evaluation, ablation and statistical inference | 30 | 24 | Strong paired confirmation and complete factorial; narrow task distribution, short horizon and limited baseline coverage |
| Reproducibility and evidence traceability | 15 | 13 | Frozen designs, source hashes and transparent assets; full external artifact verification is outside this review |
| Scientific communication and limitations | 10 | 9 | Clear distinction between exploratory and confirmatory findings; a few diagnostic claims should be narrowed |
| **Total** | **100** | **72** | Assignment completeness constrains the grade |

For a selective WWW-style research review, my present recommendation is **reject / substantial further work**, with high confidence about the experimental gaps and only moderate confidence about broader novelty. This is my assessment, not a prediction of an actual program committee. Losing to LinUCB is not itself a rejection criterion; a convincing reproduction or broadly informative negative result could be valuable without winning every baseline.

## What is already strong

1. **The central comparison is real and appropriately bounded.** The selected intervention reduces irregular cumulative pseudo-regret by 654.44 versus marginal IPS, with a paired interval [571.81, 735.41] and 20 wins in 20 seeds. The paper accurately calls this an improvement over a specific neural anchor and retains LinUCB's advantage.
2. **Selection and confirmation are separated.** The ten-seed, eight-cell development grid uses a fixed equal-environment rule. The final four-method cohort uses fresh seeds, fixed horizon and an explicit primary endpoint. The analyzer checks exact configurations, source identity, cohort coverage and counterpart controls.
3. **The inferential unit is correct.** Whole paired runs are resampled; rounds, model members and snapshots are not treated as independent observations. The sign-balance null is distinguished from the mean-effect question. Secondary tests have a declared Holm family, while unadjusted bootstrap intervals remain labeled as such.
4. **Useful negative and control results are preserved.** The normalized-IPS scale control, loss/bias factorial, LinUCB comparison and fixed-log experiments constrain the interpretation. They are more informative than reporting only the selected cell.
5. **The oracle and replay probes have appropriate caveats.** Privileged all-action fitting is not described as a deployable bandit algorithm. Ten-pass fitting is identified as exploratory, uses the same noisy labels and does not claim an online replay benefit.

## Independent numerical check

I recomputed the reported confirmation comparisons directly from `artifacts/confirmation_v3_analysis/per_seed.csv`, without importing the project's bootstrap, sign-test or Holm helpers. This was read-only analysis of completed observations, not a new scientific experiment.

- 160 unique environment/method/seed observations, all at 20,000 rounds.
- All 20 reported regret/reward paired comparisons reproduce their means, win/loss counts and percentile-bootstrap intervals using 10,000 resamples with seed 1729.
- Largest absolute discrepancy in a mean or interval endpoint: **5.7e-14**, consistent with floating-point arithmetic.
- All exact sign-test probabilities and all **nine** Holm-adjusted secondary regret probabilities match.

The checked implementation is consistent with `docs/v3_analysis_protocol.md`, `docs/v3_confirmation_plan.md`, `configs/confirmation_v3.yaml`, `scripts/analyze_v3_study.py`, `scripts/analyze_methodology_study.py` and `src/neuralbandit/analysis/statistics.py`. This verifies the reported calculations against the recorded per-seed table; it is not a new audit of every raw checkpoint or a certification of external validity.

## Major concerns and assigned work packages

### E1 — Complete the original experimental comparison

**Priority: P0 for assignment completion. Owner: reproduction lead.**

Evidence: manuscript Section 2.2 (`paper/sections/background.tex`), `docs/reproduction_contract.md`, `configs/reference.yaml`, and the locally retained original paper, Section 5. The source study evaluates repeated CoverType streams, stationary and circular label-changing settings, a 15-model bank, exploration .005 and rates {.01, .1, 1}; the manuscript's central results instead use synthetic worlds, exploration .05 and rates {.001, .01, .1}. The reference matrix exists as configuration, but the main experiment has not been executed.

**Work:** profile the reference configuration on the actual machine, fix the reproduction metric contract, then execute the declared reference comparison. Include original NB2/NB3 and the historical comparison methods needed to assess the source's main claim, rather than only running a short candidate demonstration. Separate exact source settings from any necessary interpretations.

**Acceptance criteria:** complete planned run coverage; source and preprocessing hashes; seed-level results; stationary and drift curves; explicit comparison with the source's reported classification outcomes and qualitative ranking; documented disagreements. The source's approximately 2.5-million-round horizon is figure-inferred. Its unavailable offline classifier predictions must not be replaced by `0.93*T` and called the exact historical regret. Report the approximation and a directly interpretable metric, such as cumulative mistakes and the declared late-window classification accuracy. Successful reproduction is not a required outcome; completing and analyzing the attempt is.

### E2 — Add a direct original-versus-extension comparison

**Priority: P0 for the requested original-versus-your-method evaluation. Owner: experiment-design lead.**

Evidence: the final configuration contains `v2_marginal`, `normalized_mse`, `unweighted_mse` and `linucb`. The conditional original-method comparison in Table 1 comes from a different cohort. The paper correctly acknowledges this, but the assignment's direct comparison is still missing.

**Work:** evaluate conditional NB2, marginal IPS, normalized IPS and UNW on identical environment realizations, including LinUCB as an external benchmark. Retain a matched-settings comparison to isolate weighting; separately retain source-setting reproduction so that changes in exploration and learning rates are visible.

**Acceptance criteria:** a same-cohort paired effect for UNW minus original NB2, complete methods and seeds, a declared endpoint and intervals, and no chaining of percentages across the existing v2 and v3 cohorts. Adding the unchanged original method to already inspected seeds can provide a clearly labeled post hoc paired comparison. It cannot retroactively become the predeclared v3 primary test. For a new confirmatory claim, freeze the complete comparison before evaluating a fresh, disjoint seed namespace, after checking reserved seeds. Do not reopen or overwrite the current frozen study.

### E3 — Test whether the conclusion survives meaningful changes in the problem

**Priority: P1 for external validity. Owner: benchmark lead.**

Evidence: Section 4.1 uses one generator with two temporal variants, and stationarity always uses its low-nonlinearity regime. Irregular worlds alternate nonlinear scale and redraw parameters together. Thus the paper does not isolate the effects of nonlinearity from those of changing parameters, and a large number of rounds does not provide diverse benchmark tasks.

**Work:** add a controlled nonlinear stationary setting and a real-data extension, preferably beginning with the existing CoverType extension pipeline. Include at least one substantially longer horizon. For the synthetic follow-up, vary nonlinear scale and drift separately instead of choosing only settings on which a neural method appears promising.

**Acceptance criteria:** task definitions fixed before comparison, evaluation separated from tuning, preprocessing fit outside the extension evaluation stream, all declared results retained, and a table showing where the method helps, ties or loses. CoverType is a real-data classification-to-bandit benchmark, not evidence from production Web recommendation logs. State that distinction. The aim is a meaningful scope map, not a manufactured neural victory.

### E4 — Strengthen baseline and tuning coverage

**Priority: P1 for a research submission. Owner: baseline lead.**

Evidence: Sections 2.1 and 4.2 discuss modern neural alternatives but do not evaluate one. LinUCB uses a fixed practical configuration. The neural factorial is a valid controlled comparison at inherited rates; it is not a comparison of each method after equal tuning effort.

**Work:** add a justified neural comparator, such as a carefully reproduced NeuralUCB or neural-linear method, and specify a development-only tuning budget. Keep the existing fixed-setting ablation as one question and tune-for-performance comparison as a separate question. Include at least a sensitivity check for exploration and effective step scale, because importance normalization changes the update scale and widths have very different local sensitivities.

**Acceptance criteria:** verified implementation, explicit hyperparameter search spaces and budget, identical information boundaries and paired task seeds, frozen selected settings before fresh final outcomes, and performance plus compute reporting. Do not declare the current comparison unfair simply because nominal rates are matched; matching is appropriate for the controlled intervention. The missing tuned comparison limits a stronger practical recommendation.

### E5 — Narrow the mechanism claim and add one discriminating diagnostic

**Priority: P1 for claim accuracy; new experiments optional depending on claim. Owner: diagnostics lead.**

Evidence: Section 5.3 says Table 5 "rejects a saturation-only explanation." Yet `src/neuralbandit/analysis/diagnostics.py` measures only output probabilities below 1e-6 or above 1-1e-6, at saved pre-update snapshots. It does not measure all rounds, hidden-unit saturation, moderate output saturation or local derivative magnitudes. A zero recorded value excludes only the measured extreme-output event at those observations. Similarly, a larger mean parameter-step norm does not rule out every explanation involving step scale or functional change.

**Immediate revision:** use wording such as: "The difference is not explained by this snapshot measure of extreme output saturation alone." Preserve the broader caveats already in the discussion. Rename the table's `Brier` column to `prediction MSE` or `Brier excess`, because the number is squared error to conditional means, not the ordinary realized-label Brier score.

**Optional next diagnostic:** on fixed selected-feedback logs, compare the existing updates with one predeclared intervention designed to address a particular hypothesis, for example an effective-step control or a bounded-weight update. Report prediction/ranking performance and tail/functional-step diagnostics. Explicitly account for a changed regression target if weights are clipped. For replay, compare fixed budgets and replay ages under drift rather than transferring the ten-pass stationary result directly online.

**Acceptance criteria:** the immediate prose correction requires no new seed cohort. Any new causal claim must identify what is held fixed, what changed, and what rival explanations remain. New online variants require separate development and untouched confirmation if promoted to confirmed improvements.

## Minor revisions with high value

- **Report time cautiously.** Section 5.3 already says timings include diagnostics and three-worker contention, which is good. If speed is promoted to a central claim, add CPU model, OS/library versions, repeated single-worker timings after warm-up, and separate learner cost from instrumentation. No such benchmark is needed merely to retain the existing qualified descriptive observation.
- **Show individual paired effects.** A compact paired-difference plot or supplementary table would expose heterogeneity more directly than mean cumulative curves with seed-SD bands. Existing data suffice; this is presentation, not a new confirmation.
- **Show adaptation explicitly if robustness to drift becomes a headline.** Use a predeclared change-aligned or windowed regret summary. Keep seeds as inferential replicates; multiple change events within a run are correlated. Any retrospective plot should remain descriptive.
- **Report uncertainty for diagnostic averages where useful.** Four replay worlds support a useful controlled demonstration, but not a broad population claim. Show each world's paired one-pass/ten-pass result, and avoid treating the two loggers on a world as independent worlds.
- **Do not infer architectural superiority from the selected cell.** The small score differences among unweighted loss/bias variants do not establish that MSE or missing biases are optimal. The manuscript currently handles this appropriately; preserve that qualification.

## What I would not require

I would not demand 50 or 100 seeds by default: the present effect is consistent across 20 paired seeds and the calculation is sound. I would not replace the frozen sign test after seeing results, pool old and new cohorts, add seeds until a favored result appears, or erase unfavorable LinUCB outcomes. I would not require a new regret theorem or universal baseline victory to make a worthwhile empirical paper. The high-value improvements are completion of the original comparison, a direct paired extension comparison, broader settings, and tighter claim-to-measurement alignment.

## Submission gate

For a strong course submission, complete E1 and E2, make the small E5 wording corrections, and provide the actual reproducible repository/release. For a credible WWW research submission, E3 and E4 plus a stronger explanation of what the community learns are also substantial priorities. Better formatting alone will not resolve these gaps.

# Submission readiness and review-resolution matrix

Independent internal review, 3 December 2026, updated after the reference publication gate passed at 12:32 UTC. This is not an instructor grade, external peer review or prediction of acceptance. It assesses current paper sources, the responses to reviews 00–05 and the completed reference/V3/V4/V5 evidence. No learner, bootstrap rerun, source change or frozen-file edit was performed for this review. Reference text and gated numerical assets are now integrated; final layout and release access require their own checks.

## Readiness assessment

**Course package:** the required scientific sequence is now present: a completed historical reproduction attempt, direct original-mechanism comparison, broader extension, ablations and independent confirmation. The original neural advantage was **not reproduced**, and that negative result is now stated in the abstract and reference results. The work is scientifically credible within its stated scope, but delivery still requires final PDF/slide validation and an accessible versioned release. Deferred author metadata is a user preference, not a scientific deficiency or a reason to reopen an unwanted question.

**Research quality:** the completed comparisons support a careful empirical investigation, not a broadly superior contextual-bandit algorithm. A stronger WWW research submission remains unestablished because algorithmic novelty is limited, modern neural and tuned drift-aware linear comparisons are absent, generality is narrow, and the causal reason for the gain is not isolated. The completed reconstruction that failed to recover the source neural advantage is useful negative evidence; it does not prove the source result wrong or resolve novelty and external validity. Losing to LinUCB is evidence to interpret, not an automatic rejection criterion.

No new blocking numerical or theoretical error was identified in the completed V3–V5 claims. This conclusion relies on the completed independent numerical receipts and the present source/table inspection; it is not a claim that this review reran the entire experiment or re-established every recorded result from raw checkpoints.

## What is complete and what is still pending

| Component | Evidence/status at this review | Readiness consequence |
|---|---|---|
| V3 weighting investigation | 200 development + 160 confirmation runs; 7.2M rounds | Complete, separately analyzed |
| V4 direct/broader evaluation | 600 runs; 18M rounds; independent receipt passed | Complete; original-mechanism comparison and broader tasks are no longer missing |
| V5 committee-size study | 80 development + 160 confirmation runs; 4M rounds; independent receipt passed | Complete negative composite confirmation decision; do not rescue it with extra seeds |
| **Completed V3–V5 total** | **1,200 runs / 29.2M rounds** | Excludes V2, pilots, offline diagnostics and software demos |
| Historical reference | **100 runs / 250M rounds completed**; independent publication gate passed | Original neural advantage not reproduced; outcome assessed below |
| **All completed scientific matrices** | **1,300 runs / 279.2M rounds** | Reference + V3–V5; studies and inferential families remain separate |
| Paper/talk sources | Reference/V3–V5 integrated; complete gated paper/talk assets generated | Final layout and standalone-package validation still pending |
| Local software/reanalysis checks | Final 195 pytest tests passed; separate **36** checker fixtures; V3 relocation, V5 archived replay and six-run contribution demo | Useful scoped validation, not fresh full second-machine reproduction |
| Final package/release | Local V3/V4/V5 raw ZIPs and manifests exist; `submission-v1` is planned | **Pending** final extraction/build, upload, pinned identity and reviewer-access checks |

The final reference receipt and publication manifest are now present and passing. `artifacts/submission_final_test_validation.json` binds the final 195-test run and Ruff checks; `artifacts/reference_v4_independent_checker_tests_v7.json` records 36 passing checker fixtures. These do not certify final layout or delivery. Interim page counts and the old seven-page `paper/validation.json` do not validate the integrated release; final extraction/build/upload/access receipts remain pending.

## Resolution matrix for reviews 00–05

“Resolved” means the specific concern has an adequate implemented or manuscript response. “Partial” means wording/scope improved but the substantive research opportunity remains. Reference execution is now closed by its full passing gate; final integration and release are not closed merely because their scripts exist.

| Earlier concern | Current response/evidence | Assessment and remaining action |
|---|---|---|
| 00 priority 1; T1; E1; R3-1; F1: original main experiment incomplete | All 100 reference runs, final analysis and independent publication gate passed; source-comparison table and complete curves extracted | **Resolved.** Abstract/reference text and talk notes disclose that the neural advantage was not reproduced. Final layout remains a separate gate. |
| 00 priority 2; T2; E2; F2: no direct original-versus-final comparison | Complete fresh-seed V4 matrix: conditional NB2, M-IPS, N-IPS, UNW, LinUCB; 24 contrasts and all six tasks in evidence | **Resolved for matched extension settings.** No cross-cohort chaining of percentage gains. Not a comparison against NB2 at historical rates/exploration. |
| E3; R3-4; F6: only two synthetic families | Four synthetic tasks cross configured scale and drift; two 50k CoverType streams use a disjoint calibration partition | **Substantially addressed, scope remains limited.** One real dataset and synthetic label shifts are not deployment evidence. Family contrasts still change nonlinear difficulty; no broad long-horizon extension claim. |
| T3; R3-4; 00 literature priority: familiar UNW intervention, weak positioning | Background includes Byrd/Lipton, contextual-bandit bake-off and misspecification work; introduction explicitly calls UNW established practice | **Framing resolved; novelty remains partial.** Additional citations do not create a new algorithmic contribution. State the controlled empirical finding, not priority or general superiority. |
| E4; F6: modern neural and tuned practical baseline gaps | Current text explicitly says no modern neural confidence/posterior comparator, no comprehensive tuning and no tuned forgetting linear comparison | **Open research limitation, honestly disclosed.** Requires separately validated implementations, development budgets and new confirmation if stronger practical claims are sought. |
| T4; E5; 00 saturation wording | Results/discussion restrict the observation to measured extreme-output saturation; diagnostics explicitly retain other saturation possibilities | **Resolved as a claim correction.** The data do not rule out hidden saturation or other step-scale mechanisms. |
| T5; 00 parity attribution | Diagnostics say privileged feedback/optimization do not isolate parity or Adam as the cause | **Resolved as a claim correction.** Representation versus optimization is still not causally separated. |
| 00 prediction metric/selection wording; review 1 clarifications | Diagnostic label is prediction MSE; V3 selection minimizes equal-task mean regret with declared tie handling; simplicity is not invented as a selection objective | **Resolved.** V5 separately permits fewer parameters only for exact ties and never selects by runtime. |
| T6; E5 optional mechanism study | Fixed-feedback probes and broader V4 failure boundaries constrain explanations; discussion retains alternative mechanisms | **Partial.** No new matched-budget, realizability-by-logging-concentration causal study. Current manuscript makes a narrower descriptive claim, so this is not a hidden missing result. |
| Theory clarifications: weighting targets, conditioning, local variance | Method fixes history/context/parameters and separates conditional, marginal, normalized and unweighted updates; supplement gives conditional model probabilities | **Sound under the contextual-bandit reward assumption.** Reward depends on action/context, not which member selected it. No local-variance-to-regret implication is claimed. |
| Review 1/00 exploration-floor suggestion; review 05 theory check | Design states the conditional expected lower bound and explicitly distinguishes the logged greedy-to-uniform cost | **Analytic clarification resolved.** No measured oracle-floor study or explanation of the size of the LinUCB gap has been established. |
| F3: V5 support failure/efficiency overclaim | Abstract/results/discussion state p = .109375 and failure of the support rule; no noninferiority/equivalence claim | **Resolved.** Exact parameter savings and descriptive elapsed time remain separate from regret superiority and RAM. |
| F4: M=15 equations omit conditional NB2/NB3 scope | Method uses general M and all four update multipliers; background explains separate per-action NB3 selectors and interpretation | **Resolved.** V5 explicitly changes the M-dependent selector coefficient as well as the bank. |
| F5: study-global claims and counts | Design matrix and text qualify horizons, dimensionality, member counts and seed statements; V3-only supplement declares its scope | **Resolved.** V3–V5 subtotal is 1,200 / 29.2M; with certified reference, total is 1,300 / 279.2M. |
| F7: statistical units/families | V3/V4 use twenty pairs; V5 uses ten seed clusters containing four dependent tasks; secondary families are 9/23/14 | **Resolved.** SD versus CI and sign versus mean estimands remain distinct. No paper-wide familywise guarantee is asserted. |
| 00 priority 3; R3-2; F8: original-machine paths prevent use | Separate archived/fresh wrappers, controlled root mapping, extractor overrides and archive-only historical dependency preparation; guarded relocated V3 execution succeeded | **Operational archive issue addressed, broader replication limited.** Full fresh matrices were not rerun on another machine; V5 archived reanalysis used the same workspace. |
| 00 priority 4; R3-3; F8: inconsistent paper/code/evidence delivery | Current guides map source, paper, supplement, talk and local raw ZIPs; private remote is known; release/export machinery exists | **Pending final release.** Local files and provisional URLs do not satisfy verified reviewer access, final pinned packaging or download checks. |
| R3 editorial advice; review 04 page allocation | Main argument streamlined; V3 detail moved to supplement; results captions preserve uncertainty/comparators | **Content improved; final layout pending.** Build and inspect after reference insertion; do not reuse historical layout approval. |
| Review 05 P1: talk's three-method table hides M-IPS winner | `presentation/make_assets.py` now binds explicit 5.73% excess mistakes and 20/20 losses to the adverse V4 contrast; template checks pass | **Template/content resolved; final slide rendering pending.** Speaker notes repeat the counterexample. |
| Review 05 three P2 wording issues | Introduction limits fixed selector mechanics to weighting and calls N-IPS a K-rescaling test; design explicitly says family contrasts do not isolate drift at equal difficulty | **Resolved in inspected source.** No remaining contradiction with the detailed methods. |

The prior numerical grades were opinions about older snapshots. They should not be reused as current evidence, averaged, or optimized toward. This review gives no replacement numerical grade.

## Conclusion-to-evidence check

| Current conclusion | Evidence and interpretation | Review |
|---|---|---|
| V3 UNW improves the M-IPS anchor | Primary irregular benefit 654.44 / 17.04%, interval [571.81, 735.41], 20/20 wins; stationary 733.85 / 27.58% | Correct, cohort/comparator named. LinUCB wins every V3 confirmation pair. |
| V4 improves the original conditional mechanism at matched settings | Primary 919.27 / 22.36%, interval [815.17, 1,036.06], 20/20 wins; matched NB2 loses to UNW in every seed of each task | Correct. Six task results are not six independently sampled real datasets. |
| V4's result is not universal | LinUCB wins five task-level comparisons. Changing CoverType: M-IPS 24,936.05 versus UNW 26,364.65 mistakes; UNW +5.73%, twenty paired losses | Correct; present in abstract, direct-results text, talk template and notes. The percentage denominator is M-IPS. |
| Normalization/saturation controls explain only part of the story | N-IPS eliminates recorded extreme saturation without matching UNW; online trajectories and feedback diverge | Correctly limited. Not proof that saturation, variance or target bias alone causes the gain. |
| Compact committee is an efficiency candidate | 79,821 → 11,025 weights, 86.19% reduction; lower mean regret by 142.63 / 4.44%, interval [14.66, 250.05], but 8/10 signs and p = .109375 | Correctly **unsupported under the composite rule**. No equivalence/noninferiority result. |
| V5 still has baseline gaps | LinUCB lower aggregate regret by 821.25; matched NB2 higher by 1,441.12 | Correct. V5 default-irregular comparison with LinUCB is not significant; aggregate ten losses must not become “all seeds in all tasks.” |
| Artifact results are reproducible within tested scope | V3 guarded archived reanalysis, V5 archived replay, independent V4/V5 numerical audits, trace-validated six-run demo | Accurate only with stated scopes. These are not full new-machine reruns or new scientific replications. |
| Historical neural advantage is not reproduced | NB2 stationary final-window accuracy 63.1713% versus source 76%; NB3 62.2312% versus 73%; LinUCB 72.0628% versus 72% | Completed negative reproduction result under disclosed interpretations; not proof that the original paper is incorrect. |
| Changing-condition ranking depends on endpoint | Banditron lowest mean cumulative mistakes; CTS highest final-100k accuracy | Preserve both. Banditron's cumulative advantage over NB2 is not decisive from the descriptive paired interval. |

The V4 receipt checks 600 raw runs, 30 mean/SD groups, 24 comparisons, 23 secondary adjustments and 3,600 raw-input hashes. V5's receipt verifies 160 confirmation runs and fifteen contrasts, including fourteen Holm adjustments. Review 05 independently checked the displayed V4/V5 table rounding and receipt-bound hashes. The current numerical prose remains consistent with those tables. This review also inspected V3 paired records and the current V5 primary directly. For the reference update, a standard-library-only check verified nine publication input/output hashes, all four macro-recall output hashes, agreement between all ten class-diagnostic micro means and the reference final-window means, the 36-check receipt and the final 195-test log hash. The new reference-results section, abstract and exploratory supplement table were inspected; no new blocking scientific wording issue was found. The abstract now explicitly names final-window accuracy.

## Original-method fidelity and parameter distinctions

| Dimension | Historical reference | Learned/controlled extensions |
|---|---|---|
| Full committee | Widths {1,5,25,50,100} × rates {.01,.1,1}, fifteen members | Same widths × {.001,.01,.1}; V5 selected bank uses width 25 at three rates |
| Action/model exploration | epsilon .005 / gamma .1 | epsilon .05 / gamma .1 |
| Reward update | Conditional-update NB2; disclosed NB3 attribution | Conditional NB2, marginal IPS, normalized IPS and/or UNW as declared by each study |
| Linear baseline | Reference disjoint LinUCB, no appended intercept | Extension disjoint LinUCB with intercept, alpha=1, regularization=1; no forgetting |
| Data preparation | CoverType 94-feature encoding; all-context transductive threshold fitting | CoverType extension excludes fixed 10% calibration partition; synthetic tasks have d=20 |
| Horizon and label changes | 2.5M rounds, change interval 500k | V4 CoverType 50k/change interval 10k; synthetic 20k confirmation; V5 development 10k |
| Endpoint | Final-100k accuracy and perfect-label mistakes; source-classifier trajectory unavailable | Synthetic dynamic-oracle pseudo-regret or CoverType perfect-label mistakes, never pooled |

Thus V4 establishes the effect of replacing the original **update mechanism within one matched extension configuration**. It does not prove the same percentage improvement at historical epsilon/rates, over optimally tuned original NB2, or on the source paper's exact unavailable implementation. The source horizon is figure-inferred; source accuracies are rounded; transductive preprocessing, no biases, half-squared error, tie-breaking, baseline choices and NB3 reward attribution are disclosed reconstruction decisions. No tolerance for numerical equivalence should be invented after reference outcomes.

These distinctions are recoverable from the current background/design and artifact contract. A compact settings table in the final paper would improve convenience if space permits, but its absence is not presently a hidden fidelity error.

## Remaining scientific limitations

1. **Novelty/significance:** familiar UNW regression and a small architecture grid offer a bounded empirical contribution. Related work now frames this honestly but does not establish a general new mechanism or advantage.
2. **Comparators and tuning:** no modern neural confidence/posterior or neural-linear comparator, no matched development-only tuning budget across methods, and no tuned drift-aware linear baseline in V4/V5. A matched fixed-setting ablation is valid; broader best-achievable-performance claims are not supported.
3. **External validity:** one real classification dataset, artificial circular label shifts and one synthetic generator. Increasing nonlinearity without drift is useful; regime changes still alter difficulty. The experiment is motivated by Web feedback, not evidence from production traffic.
4. **Mechanism:** rare updates, different regression projections, width-dependent functional scale and altered feedback remain plausible interacting causes. Fixed logs and privileged probes narrow explanations but are not online causal isolation.
5. **Efficiency inference:** parameter counts are exact, but not RAM. Runtime includes instrumentation and contention. V5's ten seed clusters provide an inconclusive superiority decision under the declared rule, not equivalence or a confirmed quality-preserving replacement.
6. **Inference scope:** seed-randomization uncertainty is conditional on the task construction. There is no public preregistration or paper-wide multiple-testing guarantee. The documented local freezes, fresh namespaces, explicit secondary families and retained adverse results nevertheless support the stated within-study claims.

## Reference outcome — complete reconstruction, neural advantage not reproduced

**The full 100-run / 250,000,000-round reference attempt completed. Its independent publication gate passed at 2026-12-03 12:32:10 UTC. The original neural advantage was not reproduced under the disclosed reconstruction choices.** This closes the missing-experiment concern while introducing a substantive negative result that must remain visible.

`artifacts/reference_v4_independent_validation.json` records `status: passed`, `publication_gate_passed: true`, 100/100 runs and checkpoints, 250M observed rounds, sixteen paired contrasts and 25,000 raw curve points checked, with maximum numerical discrepancy zero. Its SHA-256 is `f519f39a2bde51565e05f099a04337a2780952121497b5ee3afff6a731803727`. The publication manifest records `complete_reference_publication_assets` at 12:32:14 UTC and binds the accuracy table and both curve files. The scientific source remains `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653`.

Final-window accuracy is measured over the final 100,000 predictions. Reproduced values below are mean ± sample SD over ten seeds, in percent; differences are reproduced minus the rounded source stationary value, in percentage points. No numerical source changing-condition accuracy is supplied.

| Method | Source stationary (%) | Reproduced stationary (%) | Difference (pp) | Reproduced changing (%) |
|---|---:|---:|---:|---:|
| NB2 | 76 | 63.1713 ± 2.3003 | −12.8287 | 56.1027 ± 1.8872 |
| NB3 | 73 | 62.2312 ± 2.2959 | −10.7688 | 51.6503 ± 7.5977 |
| LinUCB | 72 | 72.0628 ± 0.0957 | +0.0628 | 54.6154 ± 10.2612 |
| Linear CTS | 73 | 71.8278 ± 0.0854 | −1.1722 | 64.4837 ± 6.6634 |
| Banditron | 57 | 59.4770 ± 1.2986 | +2.4770 | 56.3464 ± 1.4835 |

The reconstructed stationary ranking is LinUCB, CTS, NB2, NB3, Banditron by mean final-window accuracy. NB2 and NB3 fall well below their source percentages and below both linear methods. LinUCB is numerically close to its rounded source value, but no equivalence margin was prespecified; this is not a formal equivalence finding. NB2 minus LinUCB final-window accuracy is −8.8915 percentage points, with descriptive paired bootstrap interval [−10.4509, −7.8502]. The NB2–NB3 final-window interval includes zero, so their point-estimate ordering should not be overinterpreted.

**Changing-condition endpoints give different rankings.** Banditron has the lowest mean cumulative mistakes, 1,179,967.7, followed by NB2 at 1,193,757.9. NB2-minus-Banditron is 13,790.2 mistakes with descriptive paired interval [−10,531.49, 42,346.56]; this does not establish a decisive Banditron advantage. CTS has the highest final-100k accuracy, 64.4837%, despite 1,436,608.6 cumulative mistakes. Its strong final window does not erase earlier mistakes. Do not describe CTS as the cumulative winner, Banditron as the final-window winner, or either point ranking as a universal robustness result. These reference intervals are descriptive and are not members of the V3/V4/V5 Holm families.

The exploratory class-balance analysis also completed: `artifacts/reference_v4_class_balance/integrity.json` records 100 runs, a fixed final-100k window, 700 class/seed cells and **zero inferential tests**. Stationary NB2 macro recall is 29.0841%, compared with its micro accuracy of 63.1713%; stationary LinUCB macro recall is 49.3339%. Under changing labels, NB2 macro recall is 20.5344% and CTS is 34.1071%. All methods/classes remain available in the output CSVs. These values describe equal-class versus frequency-weighted performance; they do not show that imbalance caused the source discrepancy or that a balancing intervention would fix it. The diagnostic was declared after execution began but before class-specific outcomes were inspected, and remains outside all frozen primary/secondary families.

No original offline-classifier regret curve can be recovered from aggregate classifier accuracy alone. The published curves correctly show perfect-label mistakes and a separately labeled analytic `(6/7)t` uniform-action expectation without an empirical variance band. Reconstruction choices, unavailable author code/predictions and source rounding limit attribution of the discrepancy. The appropriate conclusion is **a completed reproduction attempt that did not recover the reported neural advantage**, not exact replication, successful reproduction of that advantage, or evidence of error in the source paper.

## Final delivery gate

The remaining course-delivery gate is to finish rebuilding and visually checking the integrated 6–8-page main paper and supplement/talk, compile final standalone archives after extraction, and verify that the exact commit/tag plus raw-evidence assets are accessible to the intended reviewer. Reported intermediate counts of seven main-paper pages, six supplement pages and sixteen talk frames are not final layout approval. Check the named/anonymous course copy only when the deferred metadata is supplied or the required anonymity rule is known.

The planned private-repository `submission-v1` release is not an available artifact until it is actually published and access-tested. Verify hashes and current input manifests; do not recycle a validation receipt for changed paper or talk files. The final source archive, paper ZIP, presentation ZIP, compiled PDFs, evidence manifests and all reference shards should be connected by a release index. The certified scientific total is now **1,300 runs / 279.2M rounds**; software demos remain excluded.

Once those delivery gates pass, the result is a defensible course research package with candid limitations. Stronger publication readiness still depends on the scientific gaps above, not on polishing away negative results or achieving a desired score.

## Final local document review update

After the scientific review above, the canonical seven-page main paper, six-page supplement and sixteen-frame presentation passed structural checks and visual inspection of every page. `paper/validation_v5.json` and `artifacts/submission_visual_qa.json` bind the final PDF, rendering and typesetting-input hashes. The supplement's final-page balancing overflow was corrected without changing numerical content, and the closing slide now explicitly states that the historical neural advantage was not recovered.

The delivery-stage observations elsewhere in this review describe its earlier snapshot. Final standalone package/rebuild and remote-upload status belongs to the versioned release records: `release_manifest.json`, `paper_rebuild_validation.json`, `presentation_rebuild_validation.json` and `remote_delivery_validation.json`. Those checks must succeed before publication; the existence of a source file or destination URL is not their result. Intended-reviewer access to the private repository and deferred author metadata remain separate human finalization steps.

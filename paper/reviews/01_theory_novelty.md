# Review 1: theory, novelty, and interpretation

Reviewer: independent internal agent review, December 2, 2026. This is an advisory assessment, not an external peer-review decision or an instructor's grade. I read the manuscript, reproduction contract, theory audit, and the relevant committee, selector, and neural-bandit implementation. I did not modify the paper or run new experiments.

**Recommendation: major revision before the course submission; reject in its present form as a full WWW research paper.** My provisional course assessment is **75/100**, with high credit for mathematical care and methodological honesty, but substantial deductions for the incomplete original-paper reproduction, the absent direct original-versus-final-method comparison, and limited evidence that the intervention supplies a sufficiently distinct research contribution. This score is an overall judgment, not an official rubric. Theory correctness alone is approximately **8.5/10**; novelty as presently established is approximately **3/10**.

Losing to LinUCB is not, by itself, a reason to reject a careful empirical paper. Nor must this project prove a new regret theorem. The issue is that the present scope does not yet fulfill the assignment's reproduction-and-extension sequence, and the empirical diagnosis has not yet been situated or tested broadly enough to carry a research-paper contribution.

## What is sound

1. **The estimator targets are correctly distinguished.** Section 3.2 correctly shows that marginal IPS estimates a summed action loss, dividing by K estimates the average, and removing the weights estimates a behavior-weighted surrogate with the policy held fixed. The separate-action-network architecture does not eliminate context-dependent selection bias under misspecification. The two-context example giving the unweighted optimum 0.18 is correct.
2. **The scale control is meaningful and its limits are acknowledged.** Normalized IPS is algebraically equivalent to dividing every neural step size by K for otherwise identical trajectories. Under uniform logging it coincides with unweighted learning. The implementation computes the corresponding multiplier consistently.
3. **The Rao–Blackwellization argument is correct under the usual contextual-bandit information assumptions.** Conditional and marginal IPS share the current-state expectation; marginalization removes model-sampling variation. The draft correctly declines to turn this into an ordering of entire policy trajectories.
4. **The gradient and representation calculations check out.** The MSE/BCE output derivatives, BCE/4 matching at probability 0.5, the no-hidden-bias parity identity, its logit-MSE bound under independent Uniform[-1,1] coordinates, and the local logit-Jacobian norm formula are correct. The logit lower bound is properly distinguished from a reward or regret bound.
5. **The negative findings are treated responsibly.** The paper reports the LinUCB gap, distinguishes fixed-log diagnostics from online effects, separates old and new cohorts, and does not claim calibrated uncertainty or a general theorem from a committee's disagreement.

These are substantive strengths. They should survive revision.

## Major concerns and assigned revisions

| ID | Severity and location | Concern | Assigned work and completion criterion |
|---|---|---|---|
| T1 | Blocking for the assignment; Section 2.2, background.tex | Reimplementing NB2 and running different synthetic environments does not reproduce the original paper's main experiments. The draft says so accurately, but disclosure does not complete the missing assignment step. | Reproduction owner: complete a defensible source-benchmark comparison, with the original settings and metric interpretations recorded. Show source versus reproduced results and explain discrepancies. If resources prevent this, explicitly seek evaluation as a partial reproduction; do not relabel the present synthetic results. |
| T2 | Major; Sections 2.3, 5.2, 7 | The new independent confirmation measures UNW versus a marginal-IPS intermediate baseline. The original conditional-update method is absent from that cohort. Earlier conditional-versus-marginal gains cannot establish the final modification's direct effect. | Experiments owner: compare conditional NB2, marginal IPS, normalized IPS, UNW, and LinUCB under one matched evaluation protocol. Distinguish source settings from matched modernized settings. Prefer a newly declared cohort; a retrospectively added baseline on existing seeds must be labeled post hoc. Completion is a paired direct original-versus-extension estimate, regardless of its sign. |
| T3 | Major for research novelty; Sections 1–2 and references.bib | Removing IPS is a familiar regression choice. The current related work names exploration algorithms but does not adequately position the central weighting/optimization/misspecification question. The contribution is credible as an investigation, not yet established as a new algorithmic advance. | Literature and theory owner: add a focused related-work comparison showing what is already known, what this committee setting adds, and which finding could generalize. Include the three primary-source leads below. Completion is a precise one-paragraph claim that remains true after that comparison, rather than an unsupported claim of being first. |
| T4 | Moderate overstatement; results.tex line 147, Section 5.3 | “Rejects a saturation-only explanation” is broader than the measured evidence. Zero extreme output saturation at sparse saved snapshots does not exclude hidden-unit saturation, lesser derivative attenuation, or saturation between snapshots. | Writing owner: narrow this to “removing the measured extreme-output saturation did not reproduce UNW's gain.” If a broader mechanistic rejection is retained, measure hidden and output derivative distributions over the relevant trajectory, with an intervention isolating the proposed mechanism. Completion: the claim exactly matches the observed diagnostic. |
| T5 | Moderate overstatement; diagnostics.tex lines 120–122, Section 6.3 | The larger hidden-bias advantage in the harder oracle regime is described as “exposing the parity limitation's larger relevance.” Hidden biases change optimization and the represented function class simultaneously. The parity theorem proves an obstruction, but this experiment does not isolate the obstruction as the cause of the performance difference. | Writing owner: say the finding is “consistent with a larger role for representation in this regime, without isolating parity from optimization.” For a stronger explanation, compare matched teacher families with and without the even interaction and quantify approximation error separately from optimization error. |
| T6 | Major opportunity for a stronger contribution; Sections 3.2, 6, 7 | The current story has several plausible mechanisms but does not determine which conditions make weighting helpful or harmful. One positive configuration and one global scaling control do not resolve tuned step size, width-dependent functional scale, or finite fitting budget. | Methodology owner: predeclare one small mechanism study with matched feedback, equal tuning/update budgets, realizable and misspecified teachers, and multiple logging concentrations. Compare UNW and normalized IPS across a shared learning-rate or functional-step budget. Completion is an interpretable interaction or boundary condition, including failures; not merely another best-performing cell. |

For T6, do not use the existing confirmation to choose settings or repeatedly reopen it. The current results remain one completed study. New development and confirmation should be labeled separately.

## Specific mathematical clarifications

**State the conditioning in the marginalization argument.** Section 3.2 should explicitly condition on pre-action history and context, require that the reward distribution depends on the action rather than which model was sampled, and define G as the selected-action gradient for one fixed committee member. Then the conditional model probability is q(m) pi_m(A) / p(A), and summing the conditional estimator immediately gives G_A / p(A). These are implicit in the current formulation, not a discovered counterexample.

**Call the prediction diagnostic excess Brier or mean squared error to conditional means.** Table 5 currently labels it “Brier” while its caption defines squared error to the true means. That is the reducible component of expected binary Brier loss, not the full Brier score against realized outcomes. The caption makes the quantity recoverable, but the label should be precise. No calibration claim follows from this metric.

**Include forced-exploration cost when interpreting the linear comparison.** With fixed epsilon, write the committee's action distribution as p(a) = (1-epsilon) rho(a) + epsilon/K, and define Delta(a) = max_b mu(b) - mu(a). Its conditional expected instantaneous pseudo-regret is

\[
(1-\epsilon)\sum_a \rho(a)\Delta(a)
 + \frac{\epsilon}{K}\sum_a\Delta(a)
 \;\geq\; \frac{\epsilon}{K}\sum_a\Delta(a).
\]

This is a decomposition of expected regret, not a pathwise lower bound on the realized action trace. It shows that even perfect greedy prediction pays a continuing uniform-exploration cost. LinUCB does not use the same fixed epsilon. The draft discloses that difference; reporting this component or a matched-exploration diagnostic would make the interpretation sharper. It does **not** establish that exploration explains most of the observed LinUCB gap, and the result should not be used to dismiss the stronger baseline.

**Keep the asymptotic and finite-budget questions separate.** The weighting identity says nothing by itself about convergence of nonconvex SGD, and positive support is not a finite-sample accuracy guarantee. The draft largely gets this right. Any proposed optimizer, replay, or weight clipping extension must state its actual target and compare matched budgets; there is no automatic inherited contextual-bandit regret guarantee.

## Primary-source literature to incorporate

These are specific positioning leads, not an exhaustive novelty search:

- Byrd and Lipton study how importance weighting interacts with neural training duration and regularization. Their setting differs from adaptive contextual-bandit feedback, so it should motivate a distinction rather than be treated as already proving this paper's result. [What is the Effect of Importance Weighting in Deep Learning?](https://proceedings.mlr.press/v97/byrd19a.html)
- Bietti, Agarwal and Langford compare practical contextual-bandit methods and loss estimators across many datasets; their strong simple-greedy baseline is especially relevant to motivating single-model and simpler-policy controls. [A Contextual Bandit Bake-off](https://www.jmlr.org/papers/v22/18-863.html)
- Krishnamurthy, Hadad and Athey study regression-based contextual bandits under misspecification, with an explicit safe-policy mechanism and guarantees. Distinguish their controlled algorithmic response to misspecification from this manuscript's empirical surrogate-risk change. [Adapting to misspecification in contextual bandits with offline regression oracles](https://proceedings.mlr.press/v139/krishnamurthy21a.html)

The manuscript already cites SquareCB and correctly says that ordinary unweighted SGD with epsilon-greedy exploration does not instantiate that reduction. Retain that distinction.

## Suggested contribution after revision

A defensible contribution could be: a faithful reproduction followed by a controlled demonstration that reward-model weighting, fitting budget, and misspecification interact in neural committees, with a simple modification that improves the original under specified conditions and fails under others. That can satisfy the course challenge without inventing a new exploration algorithm or forcing a win over LinUCB.

For a research submission, the added value needs stronger external evidence or a sharper generalizable insight. Adding a large architecture, an LLM, or a new name to unweighted regression would not supply it. First complete T1–T3 and fix T4–T5; then choose one focused T6 study instead of expanding the intervention space without controls.

**Readiness gate:** the current paper is a technically careful review draft. It becomes a stronger course submission when the original reproduction and direct extension comparison are present and the contribution is positioned accurately. A full WWW recommendation would also require convincing novelty/significance and broader support. Formatting completion and a passing source-package build do not establish those scientific criteria.

# Critical algorithm review and a testable extension

Review date: 2026-12-02. The existing project has a credible implementation and reproducible pilot infrastructure, but it has not established a research-quality improvement or reproduced the original long-horizon results. The most actionable mechanism problem is estimator variance and consequent network saturation; changing only the selector's memory does not address it.

## Source fidelity and remaining ambiguity

The implemented NB2 uses independently initialized sigmoid networks, selected-action updates in every model, and EXP3 selection. Those choices match Algorithms 1–2 and equations (1)–(3). The paper's connection count supports omitting biases. Half-squared versus squared loss scaling and the behavior probability to use when updating an unselected model are not fully specified. The implementation uses the probability of the policy that actually generated the action; substituting an unselected model's own probability would generally be biased. NB3 follows the disclosed interpretation that every selector receives the observed global reward. Author-code equivalence remains unverified. Source: [Allesiardo et al.](https://arxiv.org/pdf/1409.8191).

The exact gradient oracle, independent initialization, checkpoint replay, and selected-feedback boundary are strengths. Passing those checks establishes implementation consistency, not reproduction of the paper's learning curves. The source experiment and extension must remain separate, particularly preprocessing, regret definition, stopping horizon, and changes to baseline intercepts.

## Concrete numerical failure mechanism

With seven actions and action exploration `epsilon=0.005`, a nongreedy action has probability `1/1400`. Every network for that action receives an inverse-propensity factor of 1400. For output probability `s`, binary reward `r`, and half-squared loss, the output-logit derivative is `(s-r)*s*(1-s)`, whose magnitude is at most `4/27`. A learning-rate-one output weight can therefore move by almost 207.4 in one update when its hidden activation is near one. Initial weights lie in `[-0.5,0.5]`. This is a worst-case bound, not a measured typical update. Sigmoid saturation then makes later gradients tiny, and selector resets cannot repair the damaged predictors.

A retrospective diagnosis of the 12 existing 20,000-round synthetic pilot runs (four selector variants, three seeds) probed each final committee on 512 fresh Uniform[-1,1] contexts. The fraction of predictions below `1e-6` or above `1-1e-6`, averaged equally over runs and over the five widths within each learning rate, was:

| Network learning rate | Extreme prediction fraction |
|---|---:|
| 0.01 | 33.96% |
| 0.1 | 78.92% |
| 1.0 | 90.09% |

These thresholds describe output saturation, not classification accuracy or proof that each extreme prediction is wrong. This is retrospective mechanism evidence, not held-out confirmation. The probes cover the synthetic context distribution and should not be generalized to CoverType. The exact script and per-run rows are in `artifacts/review/algorithm_diagnostics.py` and `.json`.

## Proposed extension: marginal weighting and shared action feedback

This proposal combines two conditional-expectation estimators. Let the history and current context be fixed. Model `m` advises the epsilon-greedy policy

\[
\pi_m(a)=(1-\epsilon)\mathbf 1\{a=\arg\max_b f_{m,b}(x)\}+\epsilon/K.
\]

The selector chooses `Z ~ q`; the action is `A ~ pi_Z`. Its marginal probability is

\[
p(a)=\sum_m q_m\pi_m(a).
\]

**Neural gradient estimator.** For any played-action network, replace `1/pi_Z(A)` by `1/p(A)`. Its full-action gradient estimator changes from

\[
G_a=\frac{\mathbf1\{A=a\}}{\pi_Z(a)}g_a(R_a)
\quad\text{to}\quad
\bar G_a=\frac{\mathbf1\{A=a\}}{p(a)}g_a(R_a).
\]

**Selector reward estimator.** Replace sampled-model credit

\[
H_m=\frac{\mathbf1\{Z=m\}R_A}{q_m}
\quad\text{by}\quad
\bar H_m=\frac{\pi_m(A)R_A}{p(A)}.
\]

This shared expert estimate is the EXP4 principle: advice determines how the one observed action's importance-weighted reward contributes to each expert. EXP4 is established prior work, not a new invention of this project. The implementation retains NB2's model-probability floor and `eta=gamma_model/M`, so it is an EXP4-style modification, not a claim of exact canonical EXP4 parameterization. Source: [Auer et al., Section 7 and Figure 5](https://cseweb.ucsd.edu/~yfreund/papers/bandits.pdf).

The selector update is `log_w[m] <- retention*log_w[m] + eta*bar_H[m]`, followed by a common maximum subtraction. Existing reset and uniform controls remain available. Neither estimator uses an unobserved reward. Every policy and probability must be cached before observing the reward and updating networks.

### What can actually be proved here

Assume policies and parameters are fixed before the action draw, every action has positive probability, and reward conditional on context/action does not additionally depend on the latent selected model. Then `P(Z=m | A=a)=q_m*pi_m(a)/p(a)`. Consequently,

\[
\bar G=\mathbb E[G\mid A,R_A,\mathcal H,x],\qquad
\bar H=\mathbb E[H\mid A,R_A,\mathcal H,x].
\]

Both estimators have the same conditional mean as their originals. By the law of total covariance, their covariance reductions are positive semidefinite. This is a one-round statement at fixed state. Once the algorithms update, their trajectories differ; it does not prove lower regret, faster learning, or uniformly smaller realized updates. Nonconvex neural optimization and action-dependent shared training preclude simply importing a best-independently-trained-model guarantee. Discounted selectors also need their own analysis.

The reduction is strongest when different models recommend different actions. If every expert assigns the same probability to an action, its neural-gradient variance is unchanged. Actions no expert recommends can still have probability `epsilon/K` and factor 1400. This method therefore mitigates a variance source; it does not guarantee elimination of saturation. Shared feedback gives identical experts identical score increments, avoiding artificial relative-weight noise from choosing one model at random.

An exact three-expert enumeration in the diagnostic script verifies matching means and nonnegative covariance-reduction eigenvalues. For one action's illustrative gradient component, variance drops from 21.564 to 0.355; for an action no expert recommends, it stays 95.840. These are constructed mathematical examples, not performance measurements.

## Selector half-life is also a selectivity parameter

For approximately stationary expert reward differences `Delta`, fixed `eta`, and retention `d`, expected log-weight differences approach `eta*Delta/(1-d)`. Thus shortening half-life also flattens the selector, even if there is no drift. With `M=15`, `gamma_model=0.1`, and reward gap 0.01, approximate equilibrium log odds are 0.024, 0.096, 0.481, and 1.924 at half-lives 250, 1,000, 5,000, and 20,000. This approximation describes fixed expert values; the actual co-trained experts evolve.

A forgetting result should therefore report selector entropy, weight mass by learning rate/width, and expert disagreement. A later sensitivity experiment should separate memory from selectivity by varying `eta` jointly with retention under an explicitly documented update rule. Do not silently change `eta` in the source reproduction or claim that a shorter half-life isolates memory alone.

## Fair experiments and metrics

The minimal factorial comparison is original NB2, marginal neural weighting only, shared selector feedback only, and both modifications. Run every cell with retention one and with the same selected discount. Include uniform selection and equal-compute controls. Keep initial committee weights, contexts, reward vectors, reward scale, network architecture, action exploration, and model exploration matched. Preserve two-stage model/action sampling so the intervention is the estimator rather than a new sampling procedure. Report additional forward-pass cost: both modifications require every model's action advice, whereas original NB2 predicts only the selected model's full action vector.

Tune on separate seeds with the same trial budget. Keep this study's comparison and chosen metric fixed before inspecting new evaluation outcomes. Existing pilot results are development evidence; any new methods motivated by them need new held-out evaluation seeds for confirmatory claims. Report all factorial cells, failed runs, and negative findings.

Recommended measurements, aggregated over whole paired runs:

- **Performance:** cumulative reward and pseudo-regret; normalized regret `(oracle_expected_reward - chosen_expected_reward)` per round; end-window reward; learning-curve area; paired reward differences and confidence intervals.
- **Adaptation:** regret over fixed post-change windows, including windows truncated at the next change; worst-regime reward; recovery only when pre/post difficulty is comparable, with censoring reported.
- **Variance and stability:** actual network importance-factor quantiles and maximum; update-norm quantiles; extreme output fraction by width/rate; hidden/output logit magnitudes; one-round analytic variance ratios on fixed snapshots. Do not use an importance-factor tail as a substitute for actual gradient variance.
- **Prediction and selection:** evaluator-only all-action Brier error against conditional means (synthetic), proper probability log score with any numerical clipping explicitly restricted to metric calculation, greedy action disagreement, selector entropy, and best-in-current-bank expected reward versus mixture reward. Oracle diagnostics must never enter `act` or `observe`.
- **Efficiency:** total time, rounds/second, peak memory, and equal-wall-clock performance. A statistically better policy may still cost more compute.

Avoid reporting only the best seed, accuracy on a stochastic Bernoulli environment as if it were deterministic classification, or uncertainty intervals over individual rounds. Uncertainty estimation remains a separate research direction; committee diversity alone is not calibrated epistemic uncertainty.

## Implementation and verification status

The extension is opt-in through `importance_weighting: marginal_behavior` and `selector_feedback: shared_action`; both default to the existing estimator. It is restricted to NB2. `Decision.action_propensity` remains the conditional behavior probability for trace compatibility; the cached `network_update_propensity` is the denominator actually used by the neural update, and `marginal_action_propensity` is cached separately. Exported metadata distinguishes them.

The added tests enumerate unbiasedness and covariance reduction, verify shared-update arithmetic, check identical-expert common shifts and reset/discount behavior, compare the cached pre-update probabilities with actual parameter updates, reject incorrect mixtures, enforce scalar-only feedback, check pending checkpoint replay, and verify explicit legacy settings match defaults exactly. This establishes implementation validity. Method superiority remains an empirical question.

## Additional architecture limitation: the even part of each logit is constant

This finding follows directly from the implemented model, independently of study outcomes. For one fixed action network without hidden biases, write its output logit as `z(x)=sum_j v_j sigmoid(w_j^T x)`. Since `sigmoid(-u)=1-sigmoid(u)`,

\[
z(x)+z(-x)=\sum_j v_j,\qquad
\frac{z(x)+z(-x)}{2}=\frac12\sum_j v_j.
\]

Thus its even logit component is constant, at every width and every training state. A trainable **output bias alone** changes the constant to `b_out + sum_j v_j/2` and does not remove this limitation. Nonzero hidden biases generally do remove the restriction.

The synthetic nonlinear generator has action logits `b_a + odd_a(x) + beta_a*x_0*x_1` for dimension at least two, where `beta_a=complexity_scale*interaction_a`. The linear and sine terms are odd under full sign reversal; the product is even and nonconstant. Consequently the no-hidden-bias network cannot represent these logits exactly when `beta_a != 0`.

Under independent Uniform[-1,1] coordinates, even and odd functions are orthogonal in squared-error expectation. For a fixed action, the logit squared error of any such network is bounded below by

\[
\mathbb E[(z(X)-z^*(X))^2]\geq
\operatorname{Var}(\beta_a X_0X_1)=\beta_a^2/9.
\]

For the dimension-one generator, its interaction becomes `X_0^2`; the corresponding bound is `4*beta_a^2/45`. These are **logit approximation bounds**, not direct bounds on Brier error, classification accuracy, or bandit regret. Correct action rankings can require much less than exact conditional-mean modeling. A stochastic mixture of model policies, or a probability ensemble followed by a logit transformation, need not satisfy the same simple fixed-network identity; a linear combination of logits does retain it. Contextual mixtures and online changes must therefore be analyzed separately before claiming a policy-level impossibility.

A small numerical check on a five-hidden-unit network and 200 random three-dimensional contexts gave maximum symmetry residual `2.22e-16`. Adding nonzero hidden biases produced a symmetric-logit-sum range of `0.0552` for the altered action, while the untouched action remained constant to floating-point precision. A four-point target `x_0*x_1` at the square corners has opposite-pair logit sums `+2` and `-2`, which one constant-even network cannot reproduce. This probe is mathematical verification, not a new benchmark result.

**Fair future ablation:** compare source no-bias networks with trainable hidden biases initialized at zero while copying exactly the same initial `W1` and `W2` into every matching model/action. The present `bias: true` constructor draws hidden/output biases between model initializations, shifting subsequent weight draws; simply using the same seed does not currently guarantee matched weights across bias settings. Use separate RNG streams or explicit copied initialization. Prefer a four-way no-bias/output-only/hidden-only/both comparison to isolate the role of hidden biases; zero initialization gives identical initial predictions. Cross the architecture comparison with original and variance-reduced estimators, give both equal tuning opportunities, and use fresh evaluation seeds. Preserve the original no-bias configuration for reproduction. An appended constant input can implement hidden bias, but changes to initialization and output bias must still be documented.

## Post-hoc correction: per-context expert opportunity is not a global-selector benchmark

The stored `selector_opportunity_gap` compares the weighted committee with the expert whose greedy action has the best **hidden expected reward on each particular context**. That comparator can switch experts using evaluator knowledge at every snapshot. A context-independent EXP3 distribution is not generally capable of attaining it, even with ideal learning-rate tuning.

Let `V_tm = mu_t[argmax_a f_tm,a(x_t)]` on the actual evolving committee trajectory. Over a set of diagnostic snapshots, define

\[
O=\operatorname{mean}_t\max_m V_{tm},\quad
F=\max_m\operatorname{mean}_t V_{tm},\quad
Q=\operatorname{mean}_t\sum_m q_{tm}V_{tm}.
\]

Then total expert opportunity `O-Q` decomposes exactly into

\[
\underbrace{O-F}_{\text{context-specialist / temporal-switching gap}}+
\underbrace{F-Q}_{\text{fixed-expert selection gap}}.
\]

The first term is nonnegative. The second can be negative because a time-varying selector can outperform every fixed expert. The first also includes expert quality changing during learning and across regimes; it is **not** a pure estimate of the benefit of contextual gating. The fixed expert itself is selected in hindsight on the same snapshots, so its value is an optimistic descriptive benchmark.

The completed `runs/methodology_v2` sweep contains 210 neural runs across seven methods, three environments, and ten paired seeds, plus 30 linear baseline runs. `scripts/analyze_expert_coverage.py` reads completed artifacts only and produced `artifacts/methodology_expert_coverage/`: per-run and per-regime tables, paired-seed differences, source hashes, and interpretation notes. It averages the 200 regular-grid pre-update snapshots in each 20,000-round run, excluding the extra forced terminal off-grid sample. These are snapshot means, not exact averages over every online round. All decomposition identities were checked numerically; a two-expert toy check also verifies the possible negative fixed-expert gap.

For the original NB2 and the combined marginal/shared method, mean whole-run gap decompositions were:

| Environment | Method | Total expert opportunity | Specialist/temporal gap | Fixed-expert gap |
|---|---|---:|---:|---:|
| Stationary | Original | 0.1018 | 0.0811 | 0.0207 |
| Stationary | Marginal + shared | 0.1184 | 0.0923 | 0.0261 |
| Irregular | Original | 0.1472 | 0.1256 | 0.0216 |
| Irregular | Marginal + shared | 0.1888 | 0.1694 | 0.0195 |
| Label permutation | Original | 0.1271 | 0.1143 | 0.0129 |
| Label permutation | Marginal + shared | 0.1533 | 0.1327 | 0.0206 |

On these trajectories, roughly 78–90% of the whole-run opportunity gap comes from the context-specialist/temporal comparator rather than the gap to one fixed expert. Allowing a separate best fixed expert **within each evaluator-known regime** raises the fixed-expert benchmark. Weighting regime values by their snapshot counts within each run and then averaging seeds, the remaining within-regime specialist fractions are 79.7%, 67.5%, and 69.2% for original NB2 on stationary, irregular, and permutation worlds; they are 78.0%, 70.5%, and 64.7% for the combined method. Even within regimes, most of this measured opportunity concerns context/within-regime time variation, while a nontrivial fixed-expert selection gap remains.

The practical correction is to stop interpreting the entire rich-diagnostic opportunity gap as evidence of poorly tuned global EXP3 selection. A better bank can increase the oracle opportunity gap simply by making more good, differently specialized actions available. Moreover, each method's experts train on that method's observed feedback: comparisons of these gaps are **not** alternate runs of independently trained experts or causal attributions of improvement. Per-regime analysis uses hidden boundaries for diagnosis only; they must not become learner inputs. Paired bootstrap intervals in the artifact are exploratory, unadjusted, and based on whole runs, never individual snapshots. These results suggest hypotheses for future architecture/contextual-gating work; they do not validate those future methods.

# Version 3: objective, optimization, and architecture audit

Date: 2026-12-02. This document proposes controlled development experiments; it does not report new version-3 performance. Development seeds are **5000–5009**. Reserve **6000–6019** for a subsequently frozen final comparison. Do not consume the separately reserved 4000+ holdout. Existing version-2 results motivate hypotheses, not guaranteed improvements.

## Priorities

The next useful intervention should address the reward predictor, not assume the entire per-context expert-oracle gap is fixable by global EXP3. Distinguish three mechanisms: architecture misspecification from missing hidden biases; output-gradient saturation under sigmoid squared error; and inverse-propensity variance. Changing all three at once can produce a better configuration but cannot establish which mechanism helped.

LinUCB's advantage on a given synthetic world does not establish that neural representations are unnecessary. It combines a much smaller model, exact ridge updates, uncertainty-directed exploration, and no inverse-propensity correction to its regression. These differences can outweigh greater representational capacity at 20,000 rounds. The generator's `bernoulli_linear` setting is logistic in linear logits, not exactly linear in conditional means, but its action ranking is still determined by those logits. Weakly nonlinear regimes may remain favorable to simple predictors. These are plausible explanations to test, not causal conclusions from benchmark rankings.

## What the neural update estimates

Fix the pre-action history, context `x`, model parameters, and action distribution `p_t(a|x)`. Write `L_a(theta)=E[loss(f_theta(x,a),R_a)|history,x]`, and treat the behavior policy as **fixed** when differentiating this supervised surrogate. With selected action `A` and scalar reward `R_A`,

\[
\mathbb E\!\left[\frac{\nabla_\theta\ell_A}{p_t(A|x)}\mid\mathcal H,x\right]
=\sum_a\nabla_\theta L_a(\theta).
\]

The source update targets the **sum** of full-action losses. Multiplication by `1/K` instead targets their uniform **average**. Conditional-on-selected-model IPS and exact marginal-action IPS have this same conditional expectation; the marginal estimator removes an unnecessary random-model component of its variance.

Without correction,

\[
\mathbb E[\nabla_\theta\ell_A\mid\mathcal H,x]
=\sum_a p_t(a|x)\nabla_\theta L_a(\theta).
\]

This is the gradient of the current behavior-weighted supervised surrogate with `p_t` held fixed. It is not unbiased for the same uniform-action target. Since the policy evolves with parameters and history, the sequence need not optimize one fixed global risk. It is also not the complete derivative of `sum_a p_theta(a|x)L_a(theta)` through the policy; no policy-gradient term is being taken.

The project has independent networks for different actions, but each network shares parameters across **contexts**. Consequently context-dependent selection still changes the regression projection for a misspecified action model; separate action networks do not make the issue disappear.

### Realizability changes the interpretation, not the algebra

If the true conditional means can be represented exactly, the loss is strictly proper for those means, and all relevant context/action pairs retain adequate support, both positive-weighted and unweighted population risks have the same pointwise optimum `f(x,a)=mu(x,a)`. That does not prove convergence of nonconvex online SGD or sufficient finite-sample exploration. With misspecification, the optimal projection generally depends on the sampling weights.

For a concrete example, consider one action with a constant regressor and two equally likely contexts whose means are 0.1 and 0.9. Suppose that action is selected with probabilities 0.9 and 0.1 respectively. Its uniform-context squared-risk optimum is 0.5; its observed-action regression optimum is 0.18. IPS restores the former target. Neither target is automatically the best parameter for eventual action ranking under model misspecification.

[Chen, Lu, and Song](https://arxiv.org/pdf/2010.07283) distinguish ordinary online least squares under a correctly specified linear model from inverse-weighted estimation of a chosen misspecified projection. Their asymptotic results use assumptions that do not automatically apply to this neural, drifting experiment.

Unweighted bandit regression is therefore a legitimate alternative, not inherently an invalid use of selected feedback. [Foster and Rakhlin's SquareCB](https://proceedings.mlr.press/v119/foster20a/foster20a.pdf) updates a regression oracle on observed context/action/outcome triples. Its regret reduction relies on realizability or controlled misspecification, an online regression regret guarantee, and its specified exploration rule. Replacing our neural IPS update with unweighted SGD does **not** turn NeuralBandit into SquareCB or inherit that theorem.

### The important scale control

For full action support, `E[1/p_t(A|x)]=K`; unweighted sample loss has weight one. At identical learning rates, switching from summed IPS to unweighted regression changes the average update scale as well as the action/context weighting. Include **normalized IPS `1/(K*p)`**, implemented equivalently by dividing the network learning rates by `K`, as a same-objective scale control.

Under uniform action logging `p=1/K`, normalized IPS and unweighted updates must be pathwise identical for the same parameters, inputs, losses, and selected feedback. This provides an exact implementation check. It does not imply equivalence under adaptive nonuniform logging.

## Half-squared sigmoid loss versus Bernoulli cross-entropy

Let `s=sigmoid(z)` and `r in [0,1]`. The output-logit derivatives are

\[
\partial_z\tfrac12(s-r)^2=(s-r)s(1-s),\qquad
\partial_z\mathrm{BCEWithLogits}(z,r)=s-r.
\]

Cross-entropy removes the output sigmoid derivative. A confidently wrong prediction can therefore receive a useful output correction even when squared-error gradients nearly vanish. Hidden sigmoid derivatives remain; changing the loss does not cure hidden saturation or missing representational capacity. Both losses are proper for a Bernoulli conditional mean, but their projections differ under misspecification. A loss ablation is thus not exclusively an optimization ablation unless realizability is controlled.

Compute BCE from logits with a stable softplus/log-sum-exp expression and use the exact derivative; do not compute clipped probabilities and silently treat clipping as training. The official [PyTorch BCEWithLogitsLoss documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html) describes this stable formulation and provides an independent autograd oracle for an eventual manual-gradient implementation.

At `z=-20,r=1`, half-squared logit gradient is approximately `-2.06e-9`, while BCE's is approximately `-1`. A scalar diagnostic starting from `z=-20`, using learning rate 0.1 and repeated positive observations, crosses logit `-2` after 182 BCE updates; 400 half-squared updates leave it at approximately `-19.999999918`. This is a constructed derivative/recovery probe, not bandit performance evidence.

The same calculation also shows the risk: with `p=1/1400`, the corresponding BCE IPS gradient is nearly `-1400`. BCE can worsen rare-update overshoot if the existing learning rates are reused indiscriminately. At `s=0.5`, BCE's output derivative is four times the half-squared derivative; scaling BCE learning rates by 1/4 matches that local scale only. Away from 0.5, no single constant matches both. Give loss variants equally budgeted step-size choices and report actual update-norm tails; use the normalized-IPS control. Any clipping, adaptive optimizer, or regularization should be a separately labeled intervention.

## Missing biases are an exact, narrower architectural limitation

For the current no-hidden-bias network, `z(x)+z(-x)=sum_j v_j`; its even logit component is constant. An output bias alone changes the constant, not the restriction. The generator's `beta*x0*x1` term violates it. On symmetric independent Uniform[-1,1] coordinates, this gives a per-action logit-MSE lower bound `beta^2/9`, regardless of hidden width. This does not directly bound policy regret. See `review_algorithm.md` for the derivation and numerical check.

Use **trainable biases initialized at zero** and exactly matched `W1,W2` to isolate the intervention. Current random-bias initialization consumes RNG draws between models, so merely setting the same seed is insufficient. Output-only, hidden-only, and both-bias controls can separate adding a constant parameter from lifting the parity restriction. Increasing width or changing only the loss cannot remove the exact no-hidden-bias constraint.

## Why shared selector feedback may add little

The shared estimator improves conditional variance of credit assignment; it does not add a new reward observation, improve a bad network, or reveal how an expert would have trained under its own policy. Experts giving the same current action advice receive identical increments. This removes noisy relative credit but supplies no information to distinguish their future learning behavior. If marginal neural weighting already fixes the dominant source of trajectory instability, additional selector variance reduction may have little reward effect.

Furthermore, `mean_t max_m V_tm` is a context/time-dependent expert oracle, whereas a global selector need not attain it. Our completed expert-coverage audit found substantial differences between that ceiling and a best-fixed-expert benchmark. A larger gap to the context oracle after improving the bank can reflect more useful specialization rather than a worse selector. Neither finding justifies simply raising EXP3's learning rate. Contextual gating is a separate, higher-capacity method requiring its own calibration, exploration, and tuning controls.

## Recommended diagnostic iteration

Start with a small **fixed-feedback regression experiment**. Generate one stream of contexts, chosen actions, chosen rewards, and known behavior probabilities, and give precisely that same selected feedback to every compared learner. This isolates representation/optimization from changing data collection. Privileged conditional means remain evaluator-only. Use two worlds: an explicitly realizable teacher network with the same candidate capacity, and the existing odd-plus-even generator. Test held-out-context Brier excess, expected log loss, regret of the learned greedy policy, saturation, and update norms.

Cross no bias versus matched zero-initialized trainable hidden biases, half-squared versus stable BCE, and normalized marginal IPS versus unweighted regression. This is eight core cells. Add the current summed-IPS scale as an explicit control where needed. Uniform logging gives the exact normalized-IPS/unweighted identity check; nonuniform context-dependent logging distinguishes their misspecified targets. Use identical world and initialization streams, and equal step-size search budgets. Independent evaluation contexts are necessary because oracle selection on the same finite probe set is optimistic.

Then take a **predeclared bounded set** into closed-loop bandit development on seeds 5000–5009: original reference, the current corrected baseline, bias-only, loss-only, normalized-IPS scale-only, unweighted objective-only, and the selected combined predictor. Include LinUCB and a small single-model neural control to separate committee benefit from predictor quality. Keep exploration and selector choices common for the first diagnosis. Do not call the best development seed or the best unreported configuration the result.

After development, freeze configuration and comparison rules before opening seeds 6000–6019. Final evaluation should report paired whole-run reward/regret effects, model error, saturation, update norms, compute, and stationary/drift tradeoffs. Improvements on synthetic worlds alone do not establish a general contextual-bandit advance, and any modified method remains distinct from source-paper reproduction.

## Claims supported now

The conditional expectations, scale distinction, sigmoid derivatives, and parity restriction are algebraic statements about the implementation. The scalar recovery and two-context projection examples verify these mechanisms constructively. Which intervention improves online reward remains untested in this version. No new convergence theorem, no general guarantee that unweighted regression is better, and no guarantee that BCE or biases beat LinUCB is claimed.

## Opt-in implementation verification

The agent layer now supports independent hidden/output bias flags, zero initialization without extra RNG consumption, scaled BCE logit gradients, `normalized_marginal` weighting, and `none` weighting. The actual propensity remains in `(0,1]`; normalization is a separate update scale. Unweighted selected-model mode avoids a full committee forward pass. These choices remain explicit in metadata and checkpoint configuration.

Optional `track_update_norms` records the L2 norm of each model's applied learning-rate-scaled parameter step, including only enabled biases. It does not measure function change or normalize for width. Enabled/disabled instrumentation produces exactly identical parameters and consumes no randomness.

The combined algorithm suite passes **73 tests**, including normalized/unweighted exact equality under uniform logging, normalized IPS versus learning-rate division by the action count, finite-outcome gradient-target enumeration, matched initialization, independent bias training, parity behavior, BCE gradients against PyTorch at logits as large as ±1000, pending checkpoint replay, and update norms against actual parameter differences. A separate differential check compared the previous committed implementation with the new default across 16 combinations of NB2/NB3, bias on/off, and four selector kinds for 100 rounds each: actions, all network weights, and selector log weights remained exactly identical. This validates the opt-in implementation; no new online performance claim follows from these checks.

## Frozen-development audit: interpreting the completed replay correctly

The completed fixed-log replay used four development worlds, one pass over 4,000 selected observations, and an independent set of 1,024 evaluation contexts per world. The declared width-25/rate-.01 representative is useful for a stable comparison, but is not representative of the whole committee's numerical behavior. The online 200-run development matrix remains frozen; the observations below motivate interpretation and future diagnostics, not additions to that running grid.

For the representative, uniform logging gives greedy regret 0.12565 with normalized IPS and 0.11398 with summed IPS, compared with same-log ridge's 0.03455. Under uniform logging this neural contrast is exactly a seven-fold learning-rate contrast. It demonstrates a finite-budget benefit of a larger step **for this member**, not an intrinsic advantage of summed IPS. In fact, the mean-prediction ensemble reverses the ordering: 0.10217 for normalized IPS versus 0.10987 for summed IPS. That ensemble averages predictions before argmax; it is a different policy from NB2's mixture of individually greedy experts and cannot be substituted for EXP3 performance.

Under context-biased logging, the representative has zero measured saturation for all cells. Other declared members do not: summed-IPS MSE saturation fractions are 1.000, 0.950, and 0.812 for width/rate pairs 100/.1, 50/.1, and 25/.1. Normalized MSE at 100/.1 still has saturation 0.376; normalized BCE with scale .25 reduces that member's value to 0.127. These use the replay's 0.01/0.99 threshold, **not** the earlier 1e-6 threshold. The representative's negligible BCE/bias effect therefore neither establishes that the interventions are useless nor establishes that they help the deployed committee. Report all fixed members, selector mass, and parameter-step tails; do not silently promote the best member after seeing the evaluation set.

Ridge's strong same-log result weakens an explanation based solely on insufficient exploration: those selected observations already support a considerably better final policy for another learner. It does not isolate neural architecture as the cause. Ridge uses exact regularized fitting in a small class, while these networks use one-pass nonconvex SGD without ridge regularization. Uniform logging provides about 571 observations per action in expectation. A width-25 no-bias action network has 525 weights, and width 100 has 2,100; ridge has 21 coefficients including intercept. These counts do not constitute a sample-complexity theorem, but make finite-time fitting and regularization credible alternatives to a capacity explanation. All committee members reuse the same feedback; fifteen networks do not create fifteen independent datasets.

### Width changes the local function step, not just parameter count

For one action logit `z=v^T h`, `h=sigmoid(W^T x)`, the squared parameter-gradient norm without biases is

\[
\|\nabla_\theta z\|^2=\|h\|^2+
\|x\|^2\sum_j\{v_jh_j(1-h_j)\}^2.
\]

Trainable hidden biases add the second sum without the `||x||^2` factor; an output bias adds one. A small SGD step has first-order logit change

\[
\Delta z\approx-\eta w\,\ell'(z,r)\|\nabla_\theta z\|^2,
\]

where `w` is the effective regression multiplier. Since `||h||^2` is roughly proportional to width, equal learning rates need not produce equal function changes. A large parameter L2 norm also is not itself a function-distance norm. For MSE the response per unit prediction error and effective weight is `eta*s*(1-s)*||grad z||^2`; for BCE at scale .25 it is `.25*eta*||grad z||^2`.

An initialization-only probe used the frozen development configuration, the exact agent initialization seed stream, and 512 fresh Uniform[-1,1] contexts per seed across ten seeds and all seven actions. It read no rewards or development outcomes. At learning rate .01 and without biases:

| Width | Mean squared logit-gradient norm | MSE local response factor | BCE .25 local response factor |
|---:|---:|---:|---:|
| 1 | 0.309 | 0.000767 | 0.000774 |
| 5 | 1.530 | 0.003710 | 0.003825 |
| 25 | 7.650 | 0.016941 | 0.019124 |
| 50 | 15.241 | 0.031302 | 0.038103 |
| 100 | 30.553 | 0.053159 | 0.076383 |

The width-100 local response is about 69 times width one's for MSE and 99 times for scaled BCE. This is a local, initialization-specific sensitivity statement, not an exact finite update or convergence prediction. Initial logit RMS also increases from 0.158 to 1.519 across those widths, so BCE's .25 scaling is less closely matched to MSE in wide networks. The formula agrees with an independent PyTorch gradient-norm check. Reproducible script: `scripts/v3_initial_step_geometry.py`; provenance and per-seed values: `artifacts/v3_initial_step_geometry/`.

### Specific contrasts and inference limits for the locked eight-cell study

1. **Weighting:** normalized IPS minus unweighted within each fixed loss/bias cell. Interpret as the total algorithm effect of changing regression weights, including the subsequent feedback distribution. The fixed replay isolates matched-data effects but uses a different logger.
2. **Loss:** BCE .25 minus MSE within each weighting/bias cell. The .25 factor matches the output derivative only at `s=.5`; proper-loss projections and effective optimization scales can both differ. A null short-run contrast is not an equivalence test.
3. **Hidden biases:** enabled minus absent within each weighting/loss cell. Identical initial predictions and weights remove the old initialization confound. Failure to benefit at this sample/step budget does not refute the parity limitation; the extra parameters still have to be learned.
4. **Pure scale control:** the marginal, summed-IPS MSE anchor minus its identical normalized-marginal MSE cell. The anchor must retain marginal rather than conditional behavior weighting, as the declared version-3 plan does. Otherwise scale and estimator variance would be confounded.
5. **Interactions and external benchmark:** inspect paired, seed-level interactions descriptively and compare every cell with LinUCB. Neither the best cell nor a factorial average alone establishes a new method. Keep the declared development selection rule and freeze the one final comparison before opening seeds 6000–6019.

A future fitting study should distinguish more independent observations from more optimization passes over a fixed log, and examine losses/greedy regret at predeclared training prefixes. Width-dependent learning-rate or function-step normalization would be a new intervention requiring fresh controls, not a correction to this frozen run. The current audit found no correctness defect in the replay's chosen-feedback boundary, normalizations, initialization matching, or production gradient implementation that warrants interrupting development. Existing independent gradient and equivalence tests cover the relevant implementation paths; no source edits or outcome-driven tuning were made during this audit.

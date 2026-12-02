# V3 learning-dynamics audit

This retrospective audit uses the existing 160-run confirmation cohort, seeds 3000–3019. It does not add evidence from new runs or change the historical conclusions. The combined method improved on the matched original in that short synthetic study; marginal weighting alone also improved, while shared feedback's incremental benefit remained unestablished after correction. LinUCB still performed better and faster.

Reproduce the audit with a fresh output directory:

```powershell
uv run --frozen python scripts/v3_audit_existing.py --input runs/confirmation_v2 --output artifacts/v3_existing
```

The audit reads trusted local checkpoints and rich pre-update diagnostic arrays. Outputs include per-seed endpoints, model/phase tables, descriptive correlations, provenance hashes, and a gap figure. No learner source is changed. Snapshots are equally weighted observations of sampled contexts, not independent statistical replicates. Every model has continued learning along its host learner's own trajectory.

## What limits the selector interpretation

The saved instantaneous selector gap compares the current probability-weighted greedy score with the best current model on each context. That best model uses evaluator knowledge unavailable to a global EXP3 selector. Split it into:

1. Best per-context model minus the best model **index** in hindsight across the sampled interval.
2. That hindsight model index minus the actual probability-weighted greedy score.

The index still refers to a network whose weights change throughout the run. It is not a frozen function, independently trained expert, deployable hindsight policy, or estimate of full-stream cumulative reward.

| Environment / method | Current-bank action-coverage gap | Context/rank-change part | Hindsight fixed-index minus selector |
|---|---:|---:|---:|
| Irregular, original | 0.0210 | 0.1525 | 0.0233 |
| Irregular, marginal | 0.0113 | 0.1457 | 0.0254 |
| Irregular, combined | 0.0121 | 0.1456 | 0.0231 |
| Stationary, original | 0.0112 | 0.0900 | 0.0275 |
| Stationary, marginal | 0.0072 | 0.0762 | 0.0301 |
| Stationary, combined | 0.0064 | 0.0801 | 0.0233 |

These are mean expected-reward units on saved contexts. On irregular drift, most of the roughly 0.169 combined-method selector gap lies in the context/rank-change part, rather than the approximately 0.023 gap to one hindsight model index. Better global probability estimation alone cannot be assumed to realize the full per-context oracle gap. Improving each network can also reduce it; a more complex selector is not the automatic next step.

The context/rank-change term mixes two phenomena: different models specializing in different contexts, and their usefulness changing with training or regimes. Sparse trajectory logs do not separate them. First-versus-last-quarter model-score rank correlations average 0.18 for marginal and 0.31 for combined on irregular drift, versus 0.46 and 0.54 on stationary streams. Those differences also reflect context samples and learning. A fixed, evaluator-only probe set would be needed to distinguish temporal drift in model rankings from context variability.

## Network learning and selected configurations

The learning-rate bank in this cohort is [0.001, 0.01, 0.1]. Model order is hidden-size-major, learning-rate-minor. In `per_model_phase.csv`, average selection probability is per individual model: sum across the five widths for a learning-rate group's probability mass, or across three rates for a width's mass. Do not mistake the per-model average for group mass. Selection-weighted score contributions are saved separately so score means and probability means need not be multiplied incorrectly.

- At rate 0.1, combined-method outputs are saturated in approximately 23% of model/action snapshots; original outputs are saturated in approximately 35%. Saturation is defined as below 1e-6 or above 1−1e-6. Rates 0.001 and 0.01 show essentially zero at this strict threshold.
- Despite this, the combined method assigns about 37% of model-selection mass to rate 0.1 on irregular drift. This is not automatically erroneous: width, selection, and model quality are correlated. The model-level table supports checking the actual selected contribution.
- On irregular drift, combined-method mean Brier excess is about 0.035 for width one and 0.144 for width 100, averaging the three rates. On stationary streams the corresponding values are about 0.024 and 0.129. Larger capacity is not translating into better estimation under the present update rule.
- Combined assigns about 37% of its total probability mass to width one on irregular drift and 45% on stationary streams. Small models are already competitive; adding neural capacity is not justified by these results.

For sigmoid output `p = sigmoid(z)` and half-squared loss, the output-logit gradient is `(p−r)p(1−p)`. The gradient for sigmoid binary cross-entropy is `p−r`. The audit marks an output as wrong-and-flat when `abs(p−mu) > 0.25` and `p(1−p) < 0.01`, where `mu` is the evaluator's true conditional mean. On irregular drift, the selector-weighted fraction is approximately 15.1% for original, 6.8% for marginal, and 4.6% for combined. This identifies a plausible output-gradient attenuation mechanism, not a measurement of actual gradient norms or hidden-layer saturation. Hidden activations and full update norms were not saved.

Using BCE at the same nominal learning rate would multiply the output gradient by `1/[p(1−p)]`, including a factor of four at `p=0.5` and much larger factors near saturation. A raw same-rate comparison therefore confounds loss choice and effective step size. BCE also leaves hidden sigmoid derivatives in the hidden-layer gradient; it does not eliminate every vanishing-gradient problem.

## Early learning, static actions, and stability associations

| Environment / method | First-quarter regret/round | Last-quarter regret/round |
|---|---:|---:|
| Stationary, original | 0.1647 | 0.1132 |
| Stationary, marginal | 0.1489 | 0.0982 |
| Stationary, combined | 0.1474 | 0.0956 |
| Stationary, LinUCB | 0.0699 | 0.0151 |
| Irregular, original | 0.1698 | 0.2233 |
| Irregular, marginal | 0.1544 | 0.2069 |
| Irregular, combined | 0.1532 | 0.1991 |
| Irregular, LinUCB | 0.0794 | 0.1824 |

The irregular early/late change also reflects changed teacher difficulty; it is not an isolated forgetting measure. Stationary learning is clearer: neural regret declines but remains far above LinUCB's late-run regret.

On stationary streams, original, marginal, and combined expected total reward fall below the best fixed action in hindsight by approximately 789, 483, and 414 respectively. LinUCB exceeds that hindsight fixed-action expectation by approximately 1,213. On irregular streams the corresponding neural advantages are −258, +64, and +108, while LinUCB's is +932. The fixed action is evaluator-selected and not a deployable online comparator, but these gaps show that the bank has not reliably learned even strong context-independent action preferences on the stationary task.

Across the 20 seeds, within each method/environment, all-run weighted Brier excess has descriptive Spearman correlation with regret of about 0.53/0.69 for marginal (irregular/stationary) and 0.57/0.65 for combined. Weighted saturation correlates less consistently: combined about 0.17/0.39; original correlations are negative. Early Brier excess is a weak predictor of late regret for combined, around 0.16 irregular and 0.09 stationary. These associations do not establish that saturation causes regret; seed difficulty, training trajectories, selection, and multiple comparisons confound them. Do not optimize a saturation surrogate while ignoring actual paired reward/regret.

## Falsifiable hypotheses and controls

| Hypothesis | Necessary observation if useful | Observation that weakens it | Controlled change |
|---|---|---|---|
| Output-gradient attenuation limits useful learning | Lower wrong-flat fraction and better paired regret at matched step scale | Better prediction error but no decision improvement, or unstable BCE updates | MSE versus BCE with declared rate normalization and update-norm logging |
| Intercept learning is a bottleneck relative to LinUCB | Zero-initialized trainable biases improve learning speed or stationary action preferences | Matched-weight bias variant gives no consistent gain | Enable bias updates with zero biases and unchanged initial weights |
| Uniform-action importance weighting spends too much variance on low-value actions under model misspecification | Unweighted updates improve regret at declared scale without simply exploiting a larger effective step | Benefit disappears after scale control or harms drift adaptation | Cross loss choice with weighted versus unweighted updates |
| A larger global selector is unnecessary until experts improve | Network controls improve regret while global hindsight-index gap stays small | Large persistent fixed-index gap remains after networks improve | Keep the same global EXP3 selector during network experiments |

Neither MSE nor BCE makes an unbiased noise target fundamentally impossible: for Bernoulli rewards, both have the conditional mean as their unrestricted optimum. Under misspecification and adaptive sampling, the projection, gradient geometry, and variance differ. Marginal IPS has conditional expected gradient proportional to the sum of action losses; unweighted updates instead optimize a behavior-probability-weighted loss at the current sampling distribution. Dropping IPS is a deliberately different training objective, not a lower-variance unbiased estimate of the original objective. Its target weights evolve with the policy.

Bias control requires an implementation detail: the current `bias=True` initializer consumes extra random draws inside the model loop, changing later `w1` and `w2` draws. The new controlled variant should initialize trainable biases at zero without consuming the shared weight RNG. Assert matching `w1`/`w2` arrays and initial predictions byte-for-byte. Otherwise a supposed bias comparison also changes initialization. Biases then learn normally; a zero-valued frozen bias is not this intervention.

## Minimal next development matrix

Use development seeds 5000–5009, 20,000 rounds, stationary and irregular streams. Keep epsilon 0.05, the same 15 independent models, marginal behavior weighting as the anchor, and selected-model global EXP3 feedback. Preserve source-faithful methods separately. Six methods give 120 runs / 2.4 million rounds:

1. Anchor: half-MSE + marginal IPS, existing no-bias network.
2. Anchor + zero-initialized trainable biases only.
3. BCE + marginal IPS, no bias.
4. Half-MSE + unweighted updates, no bias.
5. BCE + unweighted updates, no bias.
6. Fixed existing LinUCB benchmark on matched streams.

For a declared reference-point normalization, use BCE rates one quarter of corresponding half-MSE rates, which matches output-logit step scales at `p=0.5`. For unweighted updates, scaling loss by the number of actions matches the IPS sum-loss gradient in expectation under uniform action sampling. These are explicit normalization conventions, not global gradient equality or an assertion of identical objectives. Log realized update magnitudes and tails, and do not silently retune just one favorable cell. If a scale sensitivity is needed, declare the same small multiplier grid and development budget before running it; the six-cell matrix alone cannot settle all rate sensitivity.

Before development, add a tiny engineering smoke cohort outside the development/final ranges. It should check finite updates, analytic gradients, behavior propensities, checkpoint restoration, and matched initialization; do not choose settings from smoke rewards. Use a persistent evaluator-only probe set to track action accuracy and model-rank changes without feeding its labels into training. Also log per-learning-rate hidden/output saturation and update norms. Score prediction quality alongside action decisions; a lower global Brier score can still produce worse action ranking.

The matrix is a diagnostic design proposal, not an instruction to claim all effects or to run every possible combination. If an isolated network change is promising, freeze one candidate, matched controls, learning rates, endpoint, and analysis before viewing final seeds 6000–6019. Keep 4000-series seeds reserved for the separate future main study. Development results remain development evidence, including all failed and unfavorable cells. Do not move to a context-conditioned selector merely because the per-context oracle gap is large.

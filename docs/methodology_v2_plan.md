# Fixed mechanism study, version 2

Declared before inspecting seeds 2000–2009. This is a diagnostic research study, not the unexecuted long-horizon historical replication or a publication-ready main evaluation. Config: `configs/methodology_v2.yaml`. Its resolved hash and source hash are frozen in `artifacts/methodology_v2_plan.json` before launch. Changes after launch require a new version and disclosure.

## Why change direction

The first pilot does not establish a benefit from selector forgetting. Retrospective reviews found near-uniform selection under the chosen short half-life, severely saturated sigmoid predictions, and too few seeds for stable uncertainty estimates. The original conditional importance estimator is unbiased; its variance is a scientific limitation, not a coding error. The reviews are in `review_algorithm.md`, `review_environment.md`, and `review_metrics.md`.

We hypothesize that variance in updates limits adaptation before model selection can help. The two interventions are exact marginal-action importance weighting for network training, and EXP4-style shared observed-action feedback for the selector. Both use only the observed action's reward. Neither observes unplayed rewards or change times. These are established estimator/expert-advice ideas applied to the committee; no new regret theorem or established novelty is claimed.

## Locked comparisons

Run 20,000 rounds, ten paired seeds (2000–2009), three synthetic families, and eight methods: 240 runs / 4.8 million rounds. Retain the original 15-model bank, initialization, exploration, neural learning rates, and SGD equations in every neural method. No hyperparameter selection occurs in this study.

| Method | Neural weighting | Selector feedback | Selector |
|---|---|---|---|
| Original NB2 | Conditional | Selected model | EXP3 |
| Discounted NB2 | Conditional | Selected model | EXP3, half-life 1000 |
| Uniform committee | Conditional | Unused | Uniform |
| Marginal only | Marginal | Selected model | EXP3 |
| Shared only | Conditional | All experts from observed action | EXP3-style exponential weights |
| Marginal + shared | Marginal | All experts from observed action | EXP3-style exponential weights |
| Marginal uniform | Marginal | Unused | Uniform |
| LinUCB | Not applicable | Not applicable | Fixed alpha 1, fitted intercept |

**Primary contrast:** marginal + shared versus original NB2 on `synthetic_irregular`, final cumulative expected pseudo-regret. Define improvement as original regret minus candidate regret. Positive is favorable. Specify the combined candidate before results, regardless of which ablation eventually performs best.

Report paired whole-seed bootstrap intervals, all seed differences, wins/ties/losses, and an exact two-sided sign test excluding ties. The sign test targets the probability of a positive paired effect, not the mean effect. Ten seeds are better than three but still small; intervals and p-values are not a substitute for effect magnitude. Other reward/regret contrasts form one disclosed Holm-adjusted exploratory family. Mechanism metrics remain descriptive, with no search over favorable significance results.

The original-vs-marginal and original-vs-shared contrasts isolate components; the combined-vs-marginal, combined-vs-shared, and combined-vs-marginal-uniform contrasts assess added value. If combined does not improve upon marginal alone or marginal-uniform, do not describe shared weighting as a successful contribution. LinUCB is an untuned contextual benchmark here; claims of beating strong tuned baselines require a subsequent fair-budget study.

## Environments and limits

- Stationary nonlinear parameter world: measure stationary cost and learning speed.
- Irregular parameter drift: dwell times sampled independently between 4000 and 7000 rounds. Changes replace the reward function and alternate nonlinear complexity. Difficulty varies; pre-change reward recovery targets are inapplicable.
- Abrupt label permutation: changes at 7000 and 14000; underlying difficulty is preserved in expectation. The base world is mostly approximable by a linear policy, so interpret this as remapping stress, not an expressivity benchmark. Algorithms do not receive the schedule. No schedule-aligned reset comparator is added.

Contexts and potential rewards are matched within seed/environment. Model initialization is identical across neural variants. Actions and later training diverge naturally. Synthetic families are controlled stress tests, not representative real-world traffic. The generator's `bernoulli_linear` alternative has a logistic link and is not an exactly linear conditional mean.

## Metrics recorded

Exact per-run reward, pseudo-regret, expected reward, best fixed action in hindsight, uniform-policy expectation, dynamic oracle expectation, throughput, and memory. Record full-stream neural update-weight maximum, fraction above 100, and descriptive weight-concentration ESS fraction; this is not a count of independent samples.

Every 100 rounds, record pre-update predictions, true evaluator-only expected reward vectors, greedy actions, model probabilities, exact mixture action probabilities, effective model count, weighted action disagreement, and saturation fraction below 1e-6 or above 1−1e-6. Record per-model expected Brier/log loss and excess Brier relative to the true mean, including unweighted, selector-weighted, and learning-rate-group summaries. Brier excess diagnoses prediction error; it alone is not a calibration certificate.

Decompose instantaneous expected policy regret exactly into bank approximation gap + selector opportunity gap + signed exploration cost. This is an evaluator-only decomposition along each method's own training trajectory, not a counterfactual causal benefit from replacing its selector. Sampled contexts are sparse observations; they cannot establish persistent rank changes on a fixed probe distribution. Record exact conditional and marginal inverse-weight second moments; gradient variance additionally depends on action-specific gradients.

Report learning curves, first/last-quarter performance, cumulative-regret area, per-seed variation, worst observed seeds, and censored post-change windows. Recovery is eligible only for equal-difficulty permutation shifts; report the fraction eligible and censored. Do not treat event windows as independent runs. Stale entropy timestamps are repaired by recording `selector_entropy_round` separately from the metric row's completed-round timestamp.

## Decision rules and next evidence

Retain negative results. An intervention is promising only if its primary effect is favorable without a large stationary cost, and measured saturation/weight variance or selection opportunity supports the proposed mechanism. A strong effect on this short synthetic study warrants an independent real-data follow-up and longer runs; it does not establish universal superiority.

Seeds 10–12 and 100–102 have already been inspected. Seeds 1000–1009 were used for environment-only review. Seeds 1900 are smoke-only; 2000–2009 are this study. Any chosen follow-up using 2010–2019 must be labeled exploratory if designed after these results. Reserve seeds 3000 and above for the next locked main evaluation. Do not reuse any reviewed cohort as fresh confirmation.

Still required before a strong research claim: fair-budget baseline tuning, exploration/learning-rate sensitivity, stronger modern neural comparison, independent CoverType evaluation, longer horizons, stable rank-change probe analysis, a prospective confirmation plan, and clear separation from the historical replication.

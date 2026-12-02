# Critical methodology review

Software correctness, estimator mathematics, and empirical performance are separate claims. Gradient/checkpoint tests do not establish source-paper replication or a better learning algorithm. The original long-horizon study remains unexecuted.

## Findings that change the direction

| Priority | Finding | Evidence and consequence |
|---|---|---|
| High | Extreme update weights | Conditional importance weights reach 1400. Pilot prediction saturation was about 34%, 79%, and 90% at the three learning rates. Selector forgetting cannot itself repair vanishing neural gradients. |
| High | Forgetting flattens selection | Half-life 250 used about 14.6 effective models of 15. Discounting changes concentration as well as memory. |
| High | Fragile uncertainty | Three seeds gave an adverse bootstrap interval excluding zero but exact sign p=.25. Report effect sizes and all seed differences without equating a narrow interval with robust discovery. |
| High | Exposed evaluation seeds | Seeds 100–102 were already reviewed. After the new short studies, main evaluation/ablation configs reserve 4000–4009. |
| Medium | Structural reward-model restriction | Without hidden biases, each network's output logit has a constant even component. It cannot exactly represent the generator's nonconstant even interaction. This is not a policy-regret lower bound. |
| Medium | Drift changes difficulty | Parameter worlds alternate oracle means around .710 and .781, invalidating recovery against the previous reward target. |
| Medium | Missing baseline context | CoverType's largest class is 48.76% of the full dataset. The earlier 47.41% discounted reward does not establish useful context learning against random accuracy alone. |
| Medium | Sparse diagnostics | Eleven single-context snapshots per 10k rounds cannot establish persistent rank changes; old logs cannot recover action disagreement or calibration. |
| Medium | Incomplete baseline/tuning evidence | Three tuning seeds, different drift timescales, no modern neural baseline or fair exploration/rate sensitivity study limit general claims. |

Saturation means extreme predictions, not proof that each prediction is wrong. The CoverType majority fraction is dataset-wide context, not a particular pilot stream's realized fixed-action reward. New runs calculate their own fixed-action comparators.

Detailed evidence and scripts: [algorithm review](review_algorithm.md), [environment review](review_environment.md), and [metrics audit](review_metrics.md).

## Why the original intervention can fail

With frozen expert quality, expected discounted log-weight separation scales approximately as `eta * reward_gap / (1 - retention)`. For eta=.1/15, reward gap .05, and half-life 250, separation is only .12, or an un-mixed weight ratio near 1.13. Model exploration flattens it further. This heuristic does not prove behavior of co-trained networks, but motivates separating memory length from selector temperature in later work.

## Implemented revision

With model advice `pi_m(a)` and model probabilities `q_m`, define `p(a)=sum_m q_m*pi_m(a)`.

- Marginal network weighting uses `1/p(a)` for played-action training.
- Shared selector feedback credits every model with `reward*pi_m(a)/p(a)`.

Under positive action support and reward depending on context/action rather than latent model identity, these are conditional-expectation versions of the original estimators: same conditional mean, reduced conditional covariance. This does not guarantee lower regret after trajectories diverge, or remove extreme weights on actions no expert recommends.

Shared expert feedback follows established [EXP4 ideas](https://proceedings.mlr.press/v15/beygelzimer11a.html). Our exploration floor and learning-rate rule make this EXP4-style, not canonical EXP4.P or new theory. The research contribution must be the evaluated application to a co-trained neural committee. Source NB2 stays the default; each change is independently configurable and tested. No hidden reward or change schedule enters training.

## Metrics and interpretation

For a bias-free hidden sigmoid layer, `z(x)+z(-x)=sum(output_weights)` for each fixed model/action. The symmetric synthetic domain includes an even `x0*x1` logit term, so increasing hidden width alone does not remove this restriction. This is not a general impossibility claim for the nonnegative CoverType domain or for a randomized committee policy. A future hidden-bias ablation should copy the same initial weight matrices and start added biases at zero; random-bias initialization otherwise changes later random draws and confounds a naive toggle comparison.

| Question | Measures | Essential limit |
|---|---|---|
| Better decisions? | Reward, expected reward, pseudo-regret | Dynamic oracle differs from an offline classifier |
| Useful context learning? | Improvement over uniform and best fixed action | Fixed action is evaluator-only hindsight |
| Earlier learning? | Quarter performance and cumulative-regret AUC | AUC weights early mistakes more heavily |
| Consistency? | Paired effects, wins/ties/losses, dispersion, worst seed | Seeds are replicates; worst-of-ten is not tail certification |
| Adaptation? | Post-change regret and censored recovery | Changing difficulty invalidates old reward targets |
| Healthier networks? | Saturation, Brier excess, expected Brier/log loss | Prediction error alone is not calibration |
| Useful selection? | Effective model count, mass, action disagreement | Disagreement is not calibrated uncertainty |
| Source of regret? | Bank coverage gap, selector opportunity gap, signed exploration cost | Bank gap concerns current greedy coverage, not irreducible architecture error; decomposition is not a causal intervention |
| Rare-update dominance? | Maximum weight, frequency above 100, weight concentration and second moments | Second-moment ratio is not gradient-variance ratio; weight ESS is not independent sample count |
| Cost? | Throughput and memory | Concurrent timings are approximate profiling evidence |

New snapshots are pre-update and timestamped. Entropy includes its own source round. Exact full-stream comparator and weight accumulators survive checkpoint resume. Evaluator-only predictions and true means are retained for descriptive follow-up.

## Prospective comparison

The [locked plan](methodology_v2_plan.md) specifies 240 runs, 4.8 million rounds, ten fresh paired seeds, eight methods, and three families. Combined marginal/shared feedback is primary regardless of which ablation looks best. A marginal-weighted uniform control tests whether shared selection adds beyond steadier training. The plan and source/config hashes were frozen before launch.

Primary endpoint: original-minus-combined pseudo-regret on irregular drift. With ten non-tied pairs the minimum two-sided sign p is 2/1024. In the 59-test secondary Holm family even this cannot pass .05/59, so secondary effects remain descriptive at this sample size. Non-rejection is not equality. Later confirmation should reduce the hypothesis family and increase seed count.

The [executed results](methodology_v2_results.md) give the findings and recommendation. Component comparisons, not trajectory plots alone, establish empirical added value.

## What remains necessary

The [exploratory sensitivity grid](sensitivity_v2_plan.md) has now compared original and extension at exploration (.005, .05) and learning-rate multipliers (1, .1), with matched initial weights and fresh seeds. Higher exploration helped; lowering learning rates alone did not consistently help. The selected .05/.1 setting is tested separately under the [locked confirmation plan](confirmation_v2_plan.md), including marginal-only to assess shared feedback's incremental value.

Then run matched CoverType comparisons with actual majority baselines, tune a nonstationary baseline, include a modern neural baseline, extend horizons, and measure expert rankings on fixed independent probe contexts around changes. Keep historical replication, mechanism diagnosis, exploratory follow-ups, and final confirmation separate. The existing `full` workflow is the earlier replication/forgetting plan; it does not yet constitute confirmation of these new variants.

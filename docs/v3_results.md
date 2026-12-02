# Why the committee underperformed, and the controlled iteration

The controlled iteration improved the neural method: **unweighted MSE reduced held-out regret by 17.04% under irregular drift and 27.58% in stationary streams versus the prior marginal-weighted neural anchor**, winning all 20 paired seeds in each environment. It retains the existing architecture, loss, and selector. LinUCB still won every paired seed. This follow-up separates feedback weighting, finite-budget fitting, architecture, and selector limitations; it does not claim a new regret theorem or full reproduction of the original paper's benchmark.

## What the swarm found

Three independent reviews covered algorithm theory and gradients, environment/feedback controls, and metrics/statistical inference. The reviewers then cross-checked the experiment and analyzer. The core implementation preserves default trajectories exactly while adding opt-in normalized IPS, unweighted selected-action regression, scaled binary cross entropy, matched zero-initialized hidden biases, and actual parameter-step diagnostics.

Replay regret values below are expected greedy-policy regret per held-out context, not cumulative online regret.

| Finding | Evidence | Interpretation limit |
|---|---|---|
| A fitting gap remains with identical feedback | In the locked log, the fixed width-25/.01 neural model has greedy regret .12565 versus .03455 for ridge under uniform logging; .13092 versus .04353 under biased logging | This is a fixed model/budget on stationary development worlds, not an online superiority theorem |
| Rare large updates matter | In biased logs, normalized IPS changes mean step norm .003237 to .003248 but maximum norm .004762 to .084254; representative regret worsens to .14708 | Weight correction changes the misspecified target too; this contrast alone does not isolate gradient variance |
| Width confounds the nominal learning rate | At initialization, width-100 versus width-1 local logit response is about 69 times larger for MSE and 99 times for scaled BCE | A local Taylor calculation is not an observed finite update or a convergence rate |
| Extra fitting helps without new labels | Ten passes over the same 4,000 rewards reduce representative regret .12565 to .08095 under uniform logging and .13092 to .10080 under biased logging | Exploratory reused test data; ten times the updates, stationary logs, and still well behind ridge |
| Capacity is constrained but not the whole explanation | Missing hidden biases forbid a nonconstant even logit component; favorable oracle MSE training nevertheless fits a useful near-linear stationary policy | Oracle fitting changes feedback, optimizer, and reuse simultaneously; it does not identify an online remedy |
| A large context-dependent expert gap is not all fixable by global EXP3 | The earlier v2 audit separates roughly .146 dynamic/contextual-bank opportunity from about .023 best-fixed-index selection gap in the combined irregular method | These concern the evolving jointly trained bank, not counterfactual independently trained experts |

See the [theory audit](v3_theory_audit.md), [environment audit](v3_environment_audit.md), [learning audit](v3_learning_audit.md), and [fixed-feedback results](v3_replay_diagnostics.md) for definitions and retained adverse results.

## Controlled fitting evidence

The locked replay compared nine neural cells on four worlds and two logging policies, totaling 72 committee fits and 288,000 committee updates, plus eight ridge controls. Every candidate within a world/logger received exactly the same selected-action Bernoulli observations. No true mean entered training. All sixteen uniform-log normalized-IPS/unweighted pairs matched final parameters and predictions bitwise, as the algebra requires. The favorable oracle experiment is separate: it exposes noiseless conditional means for diagnostic capacity fitting and is not a deployable bandit result.

The fixed representative has zero saturation at the `.01/.99` threshold, yet fits poorly. This rules out output saturation as the sole cause there. In the same full committee, high-rate/wide members can saturate heavily: under biased summed IPS, width25/.1 reaches about 81%, width50/.1 about 95%, and width100/.1 about 100%. Reporting only the representative or a bank average would hide these failures.

The additional one-versus-ten-pass comparison reused exactly the original logs, initialization, architecture, learning rate, loss, and SGD rule. The first pass reproduced all eight original representatives bitwise; later passes used a fixed shuffle schedule. It closed about 49% of the neural–ridge regret gap under uniform logging and 34% under biased logging. No optimizer was selected, no new labels were supplied, and no online replay candidate was added to the frozen grid. Replay under drift requires a separate age/window design.

## Why the interventions are theoretically distinct

For fixed history/context and full support, inverse-propensity weighting estimates the gradient of the **sum** of action losses. Dividing by the action count K gives the uniform **average** loss. At fixed nominal learning rates, normalized IPS therefore changes the scale by 1/K while preserving the population objective's minimizers. It is not a new unbiasedness result. Under uniform logging, normalized IPS equals one exactly.

Unweighted updates optimize the behavior-weighted supervised surrogate, holding the behavior policy fixed during differentiation. Under a realizable conditional reward model, positive weights preserve the pointwise optimum. Under misspecification, context-dependent sampling changes the projection. Neither statement guarantees that finite-budget nonconvex SGD finds that optimum. Unweighted SGD alone does not inherit the assumptions or exploration rule of a regression-oracle contextual-bandit theorem.

For sigmoid output s and reward r, half-square logit gradient is `(s-r)*s*(1-s)`, whereas BCE gives `s-r`. BCE scale .25 matches the former only at s=.5. It can improve corrections of confidently wrong outputs but can also amplify rare IPS updates. Hidden biases remove the exact parity restriction; they also change optimization. Matching zero biases and the original random weights avoids an initialization confound, but does not separate capacity from optimization afterward.

## Online design and inference

The [development plan](v3_development_plan.md) fixes eight factorial neural candidates: normalized/unweighted regression × MSE/BCE × hidden bias absent/present. It includes the v2 marginal-only neural anchor and LinUCB. Each method runs 20,000 rounds on stationary and irregular streams, ten development seeds each: 200 runs and four million rounds. Exploration, EXP3, widths, and nominal rates are matched among neural cells. The v2 anchor uses marginal IPS and selected-model feedback, so its contrast with normalized MSE isolates the scale control.

Selection uses only mean final pseudo-regret per round, equally across environments and seeds, with lexicographic ties. A candidate must beat the anchor's development score to qualify. One selected candidate then receives a single fresh 20-seed confirmation against the anchor, normalized-MSE scale control, matched opposite-weighting control, and LinUCB, deduplicated. No outcome-driven cohort extension is allowed. The [analysis protocol](v3_analysis_protocol.md) specifies paired whole-seed bootstrap intervals, the distinct exact sign-test null, and a fixed Holm secondary family.

Online worlds and direct diagnostic world seeds use different RNG namespaces; numeric seed labels do not pair these different studies. Online saturation uses `1e-6`/`1-1e-6`, unlike the replay threshold. Runtime is descriptive elapsed time under concurrent CPU execution, not an isolated hardware benchmark. The [artifact guide](v3_artifact_guide.md) identifies scripts, retained data, and source snapshots.

## Development outcome: selected evidence

All 200 development runs completed without failure. The frozen rule selected **unweighted_mse**, with mean regret/round .1215321 versus .1555678 for the v2 marginal anchor. The other unweighted cells scored .1220475–.1229597, whereas normalized cells scored .1565525–.1599271. The close ordering among loss/bias variants does not establish that MSE or the bias-free architecture is generally better; the selected cell is simply the winner under the declared finite rule.

| Method | Irregular cumulative regret | Stationary cumulative regret |
|---|---:|---:|
| v2 marginal anchor | 3775.515 | 2447.198 |
| Normalized MSE scale control | 3772.884 | 2489.216 |
| Selected unweighted MSE | 3034.947 | 1826.336 |
| LinUCB | 2814.555 | 655.155 |

These are ten-seed means at 20,000 rounds. The selected candidate improves on the anchor in all ten development seeds in each environment, but those data were used to select it. The 1/K scale-only control does not show the same gain. This supports testing the weighting change separately from merely reducing average update scale; it does not isolate variance from objective/distribution effects.

The normalized control nearly eliminates extreme output saturation without a corresponding regret gain. On irregular streams, selected-model-weighted saturation falls from .0463 for the anchor to zero for both normalized and unweighted MSE, while their regrets differ by about 738. Mean squared prediction error also cannot stand in for decision quality: weighted Brier excess is .04688 normalized versus .04599 unweighted. These are descriptive trajectory diagnostics. The unweighted cell has a slightly larger mean parameter step than normalized IPS but much smaller maxima, so describing its benefit simply as "smaller updates" would also be inaccurate.

The [complete development analysis](../artifacts/development_v3_analysis/review.md) retains all eight candidates and all endpoints. The [frozen confirmation](v3_confirmation_plan.md), committed before accessing seeds 6000–6019, contains four distinct methods: selected unweighted MSE, normalized MSE (both its opposite-weighting and scale control), the v2 anchor, and LinUCB. It totals 160 runs / 3.2 million rounds and nine secondary regret tests. The study stops after this cohort regardless of outcome.

## Independent confirmation

All 160 planned confirmation runs completed on seeds 6000–6019, with no failed runs or extra cohort. The frozen primary support rule passed. Mean final cumulative expected pseudo-regret over 20 seeds at 20,000 rounds:

| Method | Irregular drift | Stationary |
|---|---:|---:|
| Prior v2 marginal neural anchor | 3840.55 | 2661.19 |
| Normalized MSE scale control | 3893.76 | 2740.84 |
| **Selected unweighted MSE** | **3186.11** | **1927.35** |
| LinUCB | 2864.62 | 639.89 |

The primary irregular reduction is **654.44**, paired bootstrap 95% interval **[571.81, 735.41]**, 20 wins / 0 ties / 0 losses, exact two-sided sign p **1.907e-6**. The stationary reduction is **733.85**, interval **[628.30, 841.47]**, also 20 wins, with Holm-adjusted secondary p **1.717e-5**. Intervals are unadjusted paired whole-seed intervals; the sign test concerns the probability of improvement rather than the mean-effect null.

Against normalized MSE, the selected method reduces regret by 707.64 on irregular streams and 813.49 on stationary streams, winning every seed in both environments; both secondary Holm p-values are 1.717e-5. Thus a scalar 1/K reduction of the original IPS update does not reproduce the selected method's gain. This still does not separate the effects of update tails, misspecified regression targets, and changed online feedback trajectories.

LinUCB retains a mean advantage of **321.50** irregular and **1287.45** stationary, winning all twenty seeds in each case (Holm p 1.717e-5). The source-paper reference NB2 was not rerun in this cohort; the comparator is the explicitly named v2 marginal-only anchor. Do not combine improvements from different cohorts into a purported direct original-versus-v3 effect.

Realized reward gains over the anchor are 664.65 and 728.15, respectively, as descriptive secondary outcomes. Mean candidate elapsed time is about 5.91 seconds per 20,000-round run versus 7.44/7.42 for the neural anchor, about **20% less time** under this three-worker CPU execution. Unweighted selected-model mode avoids the marginal mode's full-bank policy forward pass. LinUCB takes about .88/.87 seconds. These timings include diagnostics and system contention and are not isolated hardware benchmarks.

The confirmation diagnostics preserve the development distinction: both normalized and unweighted MSE have zero measured extreme-output saturation at saved snapshots, while their policy regrets remain separated. On irregular streams, their mean parameter steps are .00859 and .01066, respectively; the seed-average maximum across members/rounds is 1.696 versus .0906. These are parameter-space diagnostics, not gradient-variance estimates. No diagnostic replaced the primary endpoint.

The [full confirmation report](../artifacts/confirmation_v3_analysis/review.md) contains all nine corrected secondary regret tests, descriptive reward comparisons, model-wise diagnostics, and learning curves. [Validation](../artifacts/v3_validation.json) checked **2,169 unique files**, including retained raw arrays and analysis inputs; all recorded hashes matched. The repository has **160 passing tests**, clean Ruff checks, and an extracted-wheel smoke run. Scientific source hash is `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653`. Development and confirmation total **360 runs / 7.2 million online rounds**, separate from offline diagnostic updates.

## Run the selected configuration

The validated [candidate preset](../configs/candidate_v3.yaml) uses demo/development seed 5020; it was not executed as additional evidence after confirmation.

```powershell
uv run --frozen neuralbandit run --config configs/candidate_v3.yaml --output runs/my_v3_candidate
```

The default reference configuration remains unchanged. Both the failed/neutral interventions and the successful selected configuration remain available for reproduction.

## Next methodological question

The evidence motivates a subsequent controlled fitting study: normalize functional step scale across widths, compare fixed training budgets on identical observed data, and only then compare optimizers under the same replay schedule. A linear-only baseline must remain visible; any linear-plus-neural proposal needs linear-only, neural-only, and combined ablations. Those are future experiments, not explanations established by this iteration. Longer horizons, real data, stronger tuned neural baselines, and independent replication remain necessary before a research-quality broad performance claim.

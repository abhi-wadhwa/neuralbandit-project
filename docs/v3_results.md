# Why the committee underperformed, and the controlled iteration

This follow-up separates feedback weighting, finite-budget fitting, architecture, and selector limitations. The online development/confirmation evaluation is underway; the mechanism results below are completed. The iteration does not claim to have reproduced the original paper's full benchmark or established a new regret theorem.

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

The [development plan](v3_development_plan.md) fixes eight factorial neural candidates: normalized/unweighted regression × MSE/BCE × hidden bias absent/present. It includes the v2 marginal-only neural anchor and LinUCB. Each method runs 20,000 rounds on stationary and irregular streams, ten development seeds each: 200 runs and four million rounds. Exploration, EXP3, widths, and nominal rates are matched. The v2 anchor uses marginal IPS and selected-model feedback, so its contrast with normalized MSE isolates the scale control.

Selection uses only mean final pseudo-regret per round, equally across environments and seeds, with lexicographic ties. A candidate must beat the anchor's development score to qualify. One selected candidate then receives a single fresh 20-seed confirmation against the anchor, normalized-MSE scale control, matched opposite-weighting control, and LinUCB, deduplicated. No outcome-driven cohort extension is allowed. The [analysis protocol](v3_analysis_protocol.md) specifies paired whole-seed bootstrap intervals, the distinct exact sign-test null, and a fixed Holm secondary family.

Online worlds and direct diagnostic world seeds use different RNG namespaces; numeric seed labels do not pair these different studies. Online saturation uses `1e-6`/`1-1e-6`, unlike the replay threshold. Runtime is descriptive elapsed time under concurrent CPU execution, not an isolated hardware benchmark. The [artifact guide](v3_artifact_guide.md) identifies scripts, retained data, and source snapshots.

## Next methodological question

The evidence motivates a subsequent controlled fitting study: normalize functional step scale across widths, compare fixed training budgets on identical observed data, and only then compare optimizers under the same replay schedule. A linear-only baseline must remain visible; any linear-plus-neural proposal needs linear-only, neural-only, and combined ablations. Those are future experiments, not explanations established by this iteration. Longer horizons, real data, stronger tuned neural baselines, and independent replication remain necessary before a research-quality broad performance claim.

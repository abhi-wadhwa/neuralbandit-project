# Algorithm implementation notes

## Version 2 opt-in estimator changes

NB2 now supports independent `importance_weighting: marginal_behavior` and `selector_feedback: shared_action` options. Defaults retain the reference implementation below. For pre-update expert policies `pi_m`, selector probabilities `q`, and mixture `p=sum_m q_m*pi_m`, marginal weighting uses the observed action's `p(a)` for neural training. Shared feedback gives every selector weight the score `reward*pi_m(a)/p(a)`. Both options are restricted to NB2. Their conditional-expectation derivations, assumptions, source attribution, and exact-enumeration tests are in [review_algorithm.md](review_algorithm.md).

`Decision.action_propensity` remains conditional on the sampled model. The cache and optional full trace separately record `network_update_propensity` and, where computed by the extension, `marginal_action_propensity`. These values must not be confused. Sparse evaluator snapshots record exact mixture probabilities independently of training, and never supply hidden expected rewards to the learner.

The [critical review](methodology_review.md) and [new results](methodology_v2_results.md) govern empirical claims. A variance-reduction argument is not a regret-improvement guarantee.

The main neural comparison uses one implementation with only the selector's retention factor changed. Algorithms consume contexts and selected rewards; they never receive dataset labels, regime IDs, unselected rewards, or change schedules.

## Neural networks and computational backend

Each model/action pair has an independent one-hidden-layer sigmoid network and sigmoid scalar output. Initialization uses `Uniform(-0.5,0.5)`. The default has no biases, float64 parameters, half-squared error, and one plain-SGD update per observed example. Width and learning-rate choices define a Cartesian product, in width-major order. Configurations with the same width are vectorized within a round, with no sharing of weights.

The implementation uses NumPy analytic backpropagation rather than a PyTorch optimizer for the tiny CPU online updates. This is a software-backend choice, not a change to the update equation. `test_grouped_backprop_matches_independent_pytorch_autograd` checks every parameter of multiple widths/rates against independent float64 PyTorch autograd, including optional biases and an importance weight. Float32, alternative activations, optimizer changes, and clipping are not silently substituted.

Hidden delta calculations use the old output weights. Only the played action's networks change, across all configurations. Zero reward still updates those networks. The cached conditional action propensity from the behavior model is used for every updated model. Importance-weighted gradients are additionally checked against finite differences of a full-action loss in a tiny enumerable example.

Source: [Allesiardo, Féraud, and Bouneffouf, Algorithms 1–3](https://arxiv.org/pdf/1409.8191). The precise handling of biases and half-loss scaling is a disclosed project choice because the source does not fully determine it.

## Selectors and NeuralBandit3 interpretation

EXP3 probabilities use float64 log weights and uniform exploration. Original and discounted implementations share the same class. Discounting applies to every model every round, including zero-reward rounds. Subtracting a common maximum is numerically stable and leaves the normalized policy invariant even under subsequent discounting. Half-life maps to `2**(-1/half_life_rounds)`.

A reset occurs after the final update of each configured interval, before the next decision. It resets only selector weights; networks and RNG streams continue. The uniform selector uses the same neural bank and updates, but samples models uniformly. Fixed NB1 requires exactly one configuration.

NeuralBandit3 creates one selector per action, samples a model for each action, and scores actions using those selected models. The code follows a literal reading of Algorithm 3's instruction to update *each* EXP3 vector: every action-selector's sampled model is credited with the one observed global reward divided by its own selection probability. This is not feedback from an unplayed action. Network training still updates only the played action in every model. This reading is documented because the source is terse; it must not be advertised as independently verified author-code equivalence. The exported `model_probabilities` for NB3 is an action-average for summary plots; `action_model_probabilities` retains the full matrix.

## Linear baselines

All three linear agents support `fit_intercept: true`, which appends one constant feature internally and regularizes its action-specific coefficient with the same ridge penalty. This is enabled for extension baselines because synthetic reward logits contain action-specific offsets. It defaults to false to preserve reference behavior. The public context dimension and checkpointed pending context remain unchanged; parameter matrices gain one feature. Zero-context tests verify that the enabled agents can learn which action always rewards and resume exactly from a pending observation.

LinUCB implements disjoint ridge models, with a tunable nonnegative exploration multiplier and positive ridge regularization. Its selected-arm inverse update is Sherman–Morrison; a test compares decisions and inverses against fresh direct matrix inversion over a sequence. Source: [Li et al., Algorithm 1](https://arxiv.org/pdf/1003.0146).

Discounted LinUCB uses the two design matrices from [Russac et al., Algorithm 1](https://arxiv.org/pdf/1909.09146). All arms decay in global time; regularization is replenished each round, the first matrix discounts at `g`, and the second at `g**2`. Uncertainty is the sandwich `x' V^-1 V2 V^-1 x`. The code uses a **tuned fixed alpha multiplier** instead of the paper's assumption-dependent theoretical confidence radius. Label it **D-LinUCB (fixed alpha)** in experiment tables, not as the full theoretical parameterization. Tests compare both matrices and reward sufficient statistics with exact discounted-history sums. At discount one it agrees with disjoint LinUCB. Exact positive-definite solves are deliberately used instead of an incorrect rank-one update that drops the full-rank ridge replenishment.

Linear CTS is a disjoint/block-feature Gaussian linear Thompson-sampling adaptation of [Agrawal and Goyal](https://arxiv.org/pdf/1209.3352), with tunable constant `v`. Independent scalar normal draws with mean `x' theta_a` and variance `v**2*x' A_a^-1*x` are exactly equivalent to projecting independent Gaussian parameter samples in this disjoint model. This constant exploration scale is a practical tuned setting, not the paper's theoretical horizon-dependent setting.

CTS's returned action propensity is **one conditional on its latent posterior sample**, not the marginal probability of winning the Gaussian comparison. `diagnostics()['propensity_kind']` records that distinction. Do not use that value for marginal IPS/off-policy evaluation. The agent itself uses no inverse-propensity reward correction. LinUCB is deterministic and reports propensity one.

## Banditron

Banditron implements the unbiased multiclass perceptron estimate in [Kakade, Shalev-Shwartz, and Tewari, Algorithm 1](https://dept.stat.lsa.umich.edu/~tewaria/research/kakade08efficient.pdf). Positive feedback adds the context to the played row with an inverse action probability; every round subtracts context from the greedy row. The default update scale is one. Fractional rewards are rejected. Its update matches the full-label perceptron in expectation in a three-action test.

## Checkpoints and diagnostics

Initialization, action sampling, and selector sampling have independent deterministic RNG streams. Checkpoints contain all random-generator states, pending decision/context/propensities, network/baseline parameters, and selector clocks. Tests cover pending-observation resume as well as post-observation states. Diagnostic reads return new arrays and consume no RNG; turning them on cannot change the future policy trace.

The decision token is an increasing integer scoped to the agent instance. One outstanding decision is permitted. Invalid rewards, duplicate observations, wrong tokens, invalid contexts, and unsupported numerical options raise errors rather than silently modifying the experiment.

## Validation evidence

Historical initial algorithm suite: 35 tests passed, including the independent PyTorch gradient oracle, a forced-exploration update with disagreeing models, and CTS projected moments and action frequencies checked against direct multivariate Gaussian parameter sampling. A local isolated benchmark of full 15-model NB2 with 94 features and seven actions processed approximately 3,714 rounds/second over 10,000 rounds. This is a small synthetic timing sample, not an experiment result or an end-to-end runtime guarantee. Use the runner's measured pilot profile for scheduling research runs. The v3 repository suite has 160 passing tests, recorded in `artifacts/v3_test_validation.json`.

## Opt-in learning interventions

The reference defaults remain unchanged. For NeuralBandit2, `importance_weighting` accepts `conditional_behavior` (reference), `marginal_behavior`, `normalized_marginal`, and `none`. Marginal modes compute the exact mixture action propensity before observing reward. Normalization supplies a separate scale `1/K`; the propensity itself stays a valid probability. Unweighted updates use weight one and target the current behavior-weighted supervised surrogate. `selector_feedback` independently chooses sampled-model feedback or shared-action feedback.

`committee.loss` accepts `half_squared_error` and `binary_cross_entropy`; `loss_scale` is explicit. BCE uses the stable output-logit derivative `prediction-reward`. `hidden_bias` and `output_bias` independently override the legacy `bias` flag; setting `bias_initialization: zero` adds no RNG draws and preserves every initial input/output weight. The v3 comparison uses hidden-only biases and BCE scale .25 as local controls. These are distinct scientific interventions, not silent changes to the source reproduction.

Optional `track_update_norms` records per-member applied parameter-step L2 norms without changing parameters or random draws. The runner accumulates means, maxima, and fractions above one across all rounds and restores them exactly from checkpoints. These are parameter-space diagnostics, not function-space norms or an unbiased gradient-variance estimate.

See [the v3 theory audit](v3_theory_audit.md) for conditional-expectation derivations, misspecification limits, sigmoid-loss behavior, the parity restriction, and default-trajectory equivalence tests.

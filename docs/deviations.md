# Deviations and interpretation register

This file distinguishes intentional project choices from established reproduction evidence. Update it whenever an implementation changes scientific behavior.

| Item | Classification | Consequence |
|---|---|---|
| No biases, half-squared error, lowest-index argmax | Resolution of underspecified implementation details | Disclose; sensitivity tests may be needed |
| Conditional selected-model action propensity | Explicit mathematical interpretation | Use the same convention for original and discounted methods |
| Quantile duplicates retain empty bins | Necessary deterministic preprocessing choice | Fixed 94 features; imperfect equal frequencies when inputs tie |
| Reference preprocessing uses every context | Transductive reference interpretation | Do not call this held-out deployment evaluation |
| Extension excludes a calibration partition | Deliberate extension-protocol change | Do not mix its results with reference reproduction curves |
| 2.5-million-round reference horizon | Inferred from Figure 1 axis spacing | Source image and explanation retained; not quoted as prose |
| Perfect-label regret on CoverType | Additional, explicit metric | Not interchangeable with the source's offline-classifier reference |
| Synthetic generators and shorter pilot schedules | New experimental design | Not original-paper experiments |
| NB3 credits every action selector's sampled model with joint reward | Literal Algorithm 3 interpretation requiring disclosure | Alternative attribution rules need separate method IDs |
| Exact marginal-action weighting and shared-action selector feedback | Opt-in v2 extensions | Distinct from conditional-weighted reference NB2; neither establishes a new regret bound |
| Normalized marginal IPS, `1/(K*p)` | Opt-in v3 update-scale control | Uniform average-action loss; equivalent to dividing summed-IPS network rates by K |
| Unweighted selected-action regression | Opt-in v3 objective change | Behavior-weighted surrogate; different projection under misspecification |
| Scaled BCE output gradients | Opt-in v3 loss change | Scale .25 matches half-square logit gradient only at probability .5 |
| Zero-initialized trainable hidden biases | Opt-in v3 architecture change | Initial random weights match the reference; removes its even-logit restriction |
| Fixed-log replay and privileged oracle capacity probes | Separate diagnostic experiments | Not online policy performance; true means remain evaluator-only except explicitly privileged oracle fitting |

Current status is in [the README](../README.md), [v2 results](methodology_v2_results.md), and [v3 results](v3_results.md). The earlier `results_summary.md` is historical. This register alone is not evidence of completed experiments or successful reproduction.

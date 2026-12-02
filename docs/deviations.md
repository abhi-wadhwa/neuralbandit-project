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

Current experiment completion status belongs in `docs/results_summary.md`. This register is not evidence of completed experiments or successful reproduction.

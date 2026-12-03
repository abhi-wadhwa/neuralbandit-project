# Rehearsed demonstration backup

This is saved output from six short stationary software demonstrations, not evidence for a method ranking or a drift claim. The two demo seeds and 1,000-round horizon differ from the paper studies.

Use this page if the live command is interrupted. The full repository command is `uv run --frozen python presentation/demo.py`.

## One recorded decision

These rows are round 1 at demo seed 0. UNW has unit loss weight; matched NB2 uses the reciprocal of its conditional action propensity. The compact bank can make a different decision even at initialization.

| Method | Chosen action | Observed reward | Conditional action probability | Loss weight |
|---|---:|---:|---:|---:|
| matched_nb2 | 3 | 0 | 0.957143 | 1.044776 |
| full15_unweighted | 3 | 0 | 0.957143 | 1.000000 |
| three_rate_unweighted | 6 | 0 | 0.957143 | 1.000000 |

Only context and the selected-action reward enter the learner. The full trace also contains evaluator-only pseudo-regret; that column is never provided to the policy.

## Rehearsal checks

- All six planned runs completed, for 6,000 demonstration rounds.
- Every recorded round and update-weight field was checked; trace reward and regret sums matched the run summaries.
- Recorded source identities, matched environments, run identities, finite metric values, and complete seed coverage were checked by the existing run validator.
- Report and input hashes passed readback. A relocated copy verified, and changing its result CSV was rejected.

Full benchmark conclusions, confidence intervals and adverse results are in the paper and its separate research evidence. This backup does not replace that evaluation.

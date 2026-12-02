# V3 final analysis

Validated 160 completed runs against frozen source, resolved configurations, and paired-seed coverage.

Primary `unweighted_mse` versus `v2_marginal`, irregular: regret reduction **654.436**, paired interval [571.806831545173, 735.4065465259671], wins/ties/losses 20/0/0, exact sign p=1.90735e-06. Locked primary rule supported: **True**.

## Paired regret contrasts

| Environment | Candidate vs reference | Mean reduction | Interval | Wins/ties/losses | Holm p |
|---|---|---:|---|---|---:|
| synthetic_irregular | unweighted_mse vs linucb | -321.496 | [-379.83860351173865, -264.6777484243033] | 0/0/20 | 1.71661376953125e-05 |
| synthetic_irregular | unweighted_mse vs normalized_mse | 707.641 | [655.2752549608389, 758.6248862900414] | 20/0/0 | 1.71661376953125e-05 |
| synthetic_irregular | linucb vs v2_marginal | 975.932 | [894.2556062638963, 1061.889622805003] | 20/0/0 | 1.71661376953125e-05 |
| synthetic_irregular | normalized_mse vs v2_marginal | -53.206 | [-117.23817591699182, 6.793901174056342] | 5/0/15 | 0.0827789306640625 |
| synthetic_irregular | unweighted_mse vs v2_marginal | 654.436 | [571.806831545173, 735.4065465259671] | 20/0/0 | None |
| synthetic_stationary | unweighted_mse vs linucb | -1287.454 | [-1386.0897345672545, -1190.0165759567542] | 0/0/20 | 1.71661376953125e-05 |
| synthetic_stationary | unweighted_mse vs normalized_mse | 813.489 | [727.2822985460247, 896.0341715499131] | 20/0/0 | 1.71661376953125e-05 |
| synthetic_stationary | linucb vs v2_marginal | 2021.300 | [1852.8743898155715, 2186.748230248198] | 20/0/0 | 1.71661376953125e-05 |
| synthetic_stationary | normalized_mse vs v2_marginal | -79.644 | [-148.99535931796726, -17.538895900415675] | 5/0/15 | 0.0827789306640625 |
| synthetic_stationary | unweighted_mse vs v2_marginal | 733.845 | [628.303786563911, 841.4700065399887] | 20/0/0 | 1.71661376953125e-05 |

`model_step_diagnostics.csv` preserves width and learning rate for each model and seed, including exact all-round mean/max parameter-step norms and fraction above one. Diagnostic scores are sparse pre-update sample means. Aggregate models within seeds before any across-seed uncertainty analysis.

## Limits

- Online saturation means output probabilities below 1e-6 or above 1-1e-6. Replay/probe saturation at .01/.99 has a different threshold and cannot be compared directly.
- Development selection uses final regret only; its selected score is not held-out evidence.
- The normalized-MSE control isolates a K-fold update-scale change from the summed-IPS anchor; improvement over that anchor alone does not establish an objective or architecture innovation.
- Unweighted training changes the behavior-weighted projection; it is not an unbiased estimate of the original summed-action objective.
- BCE scale .25 matches half-MSE output gradient scale only at prediction .5. Hidden-bias variants use zero biases and matching initial weights.
- Actual step norms include all updated parameters of the selected action. They depend on model width and parameterization and are not function-space changes or gradient variance.
- Separate initial-step geometry probes measure local linearized sensitivity, not observed finite online updates; do not equate them with these all-round step-norm summaries.
- Snapshot Brier, saturation, disagreement and current-bank gaps describe each evolving learner trajectory; they do not establish causal mechanisms or calibration.
- Final Holm correction covers declared secondary regret contrasts only; realized reward, cost and diagnostic comparisons are descriptive. Bootstrap intervals are unadjusted.
- Exact sign tests concern paired sign balance, not the mean-effect null. Preserve all seed effects and the locked primary decision rule.
- No historical replication, real-data superiority, new regret guarantee, or broad superiority follows from this short synthetic study.

## Figures

![regret_0.png](regret_0.png)
![regret_1.png](regret_1.png)

# Contribution software demonstration

Six short stationary runs exercise the actual update rules. These two demo seeds do not support inference, a method ranking, or a drift claim.

| Method | Seed | Rounds | Observed reward | Evaluator-only pseudo-regret | Trace |
|---|---:|---:|---:|---:|---|
| full15_unweighted | 0 | 1000 | 513 | 207.06 | [CSV](../runs/298f2967463e3a112607/trace.csv) |
| full15_unweighted | 1 | 1000 | 467 | 179.57 | [CSV](../runs/7b40851a54ed867f38e8/trace.csv) |
| matched_nb2 | 0 | 1000 | 532 | 200.13 | [CSV](../runs/5beb391bed091a7d3bb9/trace.csv) |
| matched_nb2 | 1 | 1000 | 458 | 203.55 | [CSV](../runs/59ca36026281612982d5/trace.csv) |
| three_rate_unweighted | 0 | 1000 | 500 | 164.38 | [CSV](../runs/4536e2b7494158385473/trace.csv) |
| three_rate_unweighted | 1 | 1000 | 463 | 204.43 | [CSV](../runs/304fdc31e70301416d37/trace.csv) |

Learners receive context and chosen-action reward. The trace's regret column is recorded by the evaluator and never passed to the learner.

The trace checks require scale / update propensity = 1 for UNW and 1 / conditional action propensity for matched NB2. Research conclusions come from the separate completed study cohorts.

# V3 development analysis

Validated 200 completed runs against frozen source, resolved configurations, and paired-seed coverage.

Selected candidate: **unweighted_mse**. Anchor score: 0.155568 regret/round. Selection is strictly based on equal-environment mean development regret; this is not final evidence.

## Paired regret contrasts

| Environment | Candidate vs reference | Mean reduction | Interval | Wins/ties/losses | Holm p |
|---|---|---:|---|---|---:|
| synthetic_irregular | linucb vs v2_marginal | 960.960 | [838.7566744269062, 1081.2141310836685] | 10/0/0 | None |
| synthetic_irregular | normalized_bce vs v2_marginal | -113.528 | [-196.35196494576851, -32.41633338352842] | 4/0/6 | None |
| synthetic_irregular | normalized_bce_hidden vs v2_marginal | -99.752 | [-183.25286529761314, -14.908111607620457] | 3/0/7 | None |
| synthetic_irregular | normalized_mse vs v2_marginal | 2.631 | [-71.88121977091441, 76.86046828621713] | 5/0/5 | None |
| synthetic_irregular | normalized_mse_hidden vs v2_marginal | -40.927 | [-124.69844465650002, 34.8987214935183] | 4/0/6 | None |
| synthetic_irregular | unweighted_bce vs v2_marginal | 710.646 | [638.2617452624623, 781.0906235342793] | 10/0/0 | None |
| synthetic_irregular | unweighted_bce_hidden vs v2_marginal | 717.747 | [651.7473833631129, 789.2684322386707] | 10/0/0 | None |
| synthetic_irregular | unweighted_mse vs v2_marginal | 740.568 | [649.1785262095854, 825.6901515952392] | 10/0/0 | None |
| synthetic_irregular | unweighted_mse_hidden vs v2_marginal | 692.665 | [608.8173604430714, 773.5504396669189] | 10/0/0 | None |
| synthetic_stationary | linucb vs v2_marginal | 1792.043 | [1638.4462996807779, 1925.4253324916506] | 10/0/0 | None |
| synthetic_stationary | normalized_bce vs v2_marginal | -60.843 | [-180.27467037499275, 51.04974151843213] | 4/0/6 | None |
| synthetic_stationary | normalized_bce_hidden vs v2_marginal | -40.015 | [-167.15527832197802, 85.59530787005538] | 5/0/5 | None |
| synthetic_stationary | normalized_mse vs v2_marginal | -42.018 | [-186.7347729100523, 91.5717314659518] | 4/0/6 | None |
| synthetic_stationary | normalized_mse_hidden vs v2_marginal | -45.640 | [-165.4623812856813, 75.02162754452836] | 4/0/6 | None |
| synthetic_stationary | unweighted_bce vs v2_marginal | 630.166 | [550.6058067098054, 711.7846653378373] | 10/0/0 | None |
| synthetic_stationary | unweighted_bce_hidden vs v2_marginal | 596.299 | [510.05606061725575, 683.592268696213] | 10/0/0 | None |
| synthetic_stationary | unweighted_mse vs v2_marginal | 620.862 | [538.0034443860711, 694.251388161702] | 10/0/0 | None |
| synthetic_stationary | unweighted_mse_hidden vs v2_marginal | 611.660 | [519.7851299724415, 700.4240409299306] | 10/0/0 | None |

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

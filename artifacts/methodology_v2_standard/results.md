# Experiment results

Validated completed runs: **240**.

This report describes recorded experiments. It does not certify full source-paper reproduction, novelty, or submission readiness.

## Evidence limits

- Contains smoke, pilot, tuning, or partial-reference designs; these remain exploratory regardless of run length or seed count
- Contains smoke/pilot-scale evidence (<10 seeds or <100,000 rounds); this is not a completed research evaluation
- Source-paper fidelity is interpretive: neural bias/loss conventions, NB3 reward credit, reference horizon, and practical baseline exploration settings are disclosed implementation choices, not a certified exact reproduction

## Per-method summaries

| Track / environment | Method | Seeds | Rounds | Reward mean | Regret mean | Regret definition |
|---|---|---:|---:|---:|---:|---|
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | linucb | 10 | 20000 | 11829.900 | 2948.769 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_discounted | 10 | 20000 | 10306.900 | 4484.552 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_marginal | 10 | 20000 | 10596.600 | 4193.382 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_marginal_shared | 10 | 20000 | 10597.600 | 4226.398 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_original | 10 | 20000 | 10432.500 | 4372.226 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_shared | 10 | 20000 | 10510.600 | 4284.158 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_uniform | 10 | 20000 | 9964.200 | 4847.952 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_uniform_marginal | 10 | 20000 | 10304.600 | 4517.519 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | linucb | 10 | 20000 | 11401.500 | 2756.659 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_discounted | 10 | 20000 | 10220.700 | 3925.801 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_marginal | 10 | 20000 | 10737.200 | 3421.971 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_marginal_shared | 10 | 20000 | 10735.600 | 3408.925 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_original | 10 | 20000 | 10394.800 | 3741.702 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_shared | 10 | 20000 | 10380.500 | 3773.476 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_uniform | 10 | 20000 | 10009.100 | 4143.002 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_uniform_marginal | 10 | 20000 | 10231.700 | 3918.743 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | linucb | 10 | 20000 | 13500.300 | 645.379 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_discounted | 10 | 20000 | 10634.900 | 3488.315 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_marginal | 10 | 20000 | 11444.700 | 2688.083 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_marginal_shared | 10 | 20000 | 11473.600 | 2668.004 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_original | 10 | 20000 | 11018.400 | 3120.732 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_shared | 10 | 20000 | 11204.400 | 2939.298 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_uniform | 10 | 20000 | 10331.100 | 3800.764 | pseudo_regret |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_uniform_marginal | 10 | 20000 | 10474.900 | 3656.351 | pseudo_regret |

## Paired reward differences

Differences are candidate minus original NB2, resampling paired whole seeds with 10,000 bootstrap draws. Positive values favor the candidate. Secondary comparisons are exploratory; no multiplicity-adjusted discovery claim is made.

| Environment | Candidate | Pairs | Mean difference | 95% paired bootstrap interval |
|---|---|---:|---:|---|
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | linucb | 10 | 1397.400 | [1187.388, 1635.807] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_discounted | 10 | -125.600 | [-305.502, 54.905] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_marginal | 10 | 164.100 | [-38.500, 421.105] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_marginal_shared | 10 | 165.100 | [24.700, 372.807] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_shared | 10 | 78.100 | [-83.302, 253.205] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_uniform | 10 | -468.300 | [-691.507, -253.495] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_irregular | nb2_uniform_marginal | 10 | -127.900 | [-384.902, 213.207] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | linucb | 10 | 1006.700 | [816.000, 1186.203] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_discounted | 10 | -174.100 | [-317.202, -51.200] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_marginal | 10 | 342.400 | [199.495, 500.702] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_marginal_shared | 10 | 340.800 | [116.295, 577.102] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_shared | 10 | -14.300 | [-196.402, 157.602] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_uniform | 10 | -385.700 | [-611.700, -184.790] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_permutation | nb2_uniform_marginal | 10 | -163.100 | [-258.000, -58.695] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | linucb | 10 | 2481.900 | [2026.597, 2896.400] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_discounted | 10 | -383.500 | [-611.200, -184.798] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_marginal | 10 | 426.300 | [33.393, 809.510] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_marginal_shared | 10 | 455.200 | [-114.907, 1005.605] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_shared | 10 | 186.000 | [-32.900, 503.012] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_uniform | 10 | -687.300 | [-1094.207, -367.888] |
| methodology_v2_fixed_mechanism_study / pilot / synthetic_stationary | nb2_uniform_marginal | 10 | -543.500 | [-1323.822, 103.907] |

## Adaptation diagnostics

`adaptation_per_seed.csv` aggregates change events within each run. Event windows stop at the next change or run end. Recovery fractions exclude inapplicable regimes; mean recovery times condition on observed recovery and must not be interpreted as uncensored overall means. No individual change event is treated as an independent replicate.


## Figures

Curve bands are ±1 sample SD across seeds, not confidence intervals. Diagnostic figures use the smallest seed for each method, not the best-performing seed.

![curves_1610d3ca98](figures/curves_1610d3ca98.png)

![compute_1610d3ca98](figures/compute_1610d3ca98.png)

![selector_1610d3ca98_088a377f](figures/selector_1610d3ca98_088a377f.png)

![network_scores_1610d3ca98_088a377f](figures/network_scores_1610d3ca98_088a377f.png)

![selector_1610d3ca98_319df13f](figures/selector_1610d3ca98_319df13f.png)

![network_scores_1610d3ca98_319df13f](figures/network_scores_1610d3ca98_319df13f.png)

![selector_1610d3ca98_75e58b7d](figures/selector_1610d3ca98_75e58b7d.png)

![network_scores_1610d3ca98_75e58b7d](figures/network_scores_1610d3ca98_75e58b7d.png)

![selector_1610d3ca98_d468a78f](figures/selector_1610d3ca98_d468a78f.png)

![network_scores_1610d3ca98_d468a78f](figures/network_scores_1610d3ca98_d468a78f.png)

![selector_1610d3ca98_95b1590e](figures/selector_1610d3ca98_95b1590e.png)

![network_scores_1610d3ca98_95b1590e](figures/network_scores_1610d3ca98_95b1590e.png)

![selector_1610d3ca98_57e1c005](figures/selector_1610d3ca98_57e1c005.png)

![network_scores_1610d3ca98_57e1c005](figures/network_scores_1610d3ca98_57e1c005.png)

![selector_1610d3ca98_5f2b7b63](figures/selector_1610d3ca98_5f2b7b63.png)

![network_scores_1610d3ca98_5f2b7b63](figures/network_scores_1610d3ca98_5f2b7b63.png)

![selector_1610d3ca98_d3e8838e](figures/selector_1610d3ca98_d3e8838e.png)

![network_scores_1610d3ca98_d3e8838e](figures/network_scores_1610d3ca98_d3e8838e.png)

![curves_32606bc735](figures/curves_32606bc735.png)

![compute_32606bc735](figures/compute_32606bc735.png)

![selector_32606bc735_088a377f](figures/selector_32606bc735_088a377f.png)

![network_scores_32606bc735_088a377f](figures/network_scores_32606bc735_088a377f.png)

![selector_32606bc735_319df13f](figures/selector_32606bc735_319df13f.png)

![network_scores_32606bc735_319df13f](figures/network_scores_32606bc735_319df13f.png)

![selector_32606bc735_75e58b7d](figures/selector_32606bc735_75e58b7d.png)

![network_scores_32606bc735_75e58b7d](figures/network_scores_32606bc735_75e58b7d.png)

![selector_32606bc735_d468a78f](figures/selector_32606bc735_d468a78f.png)

![network_scores_32606bc735_d468a78f](figures/network_scores_32606bc735_d468a78f.png)

![selector_32606bc735_95b1590e](figures/selector_32606bc735_95b1590e.png)

![network_scores_32606bc735_95b1590e](figures/network_scores_32606bc735_95b1590e.png)

![selector_32606bc735_57e1c005](figures/selector_32606bc735_57e1c005.png)

![network_scores_32606bc735_57e1c005](figures/network_scores_32606bc735_57e1c005.png)

![selector_32606bc735_5f2b7b63](figures/selector_32606bc735_5f2b7b63.png)

![network_scores_32606bc735_5f2b7b63](figures/network_scores_32606bc735_5f2b7b63.png)

![selector_32606bc735_d3e8838e](figures/selector_32606bc735_d3e8838e.png)

![network_scores_32606bc735_d3e8838e](figures/network_scores_32606bc735_d3e8838e.png)

![curves_ad19e43a45](figures/curves_ad19e43a45.png)

![compute_ad19e43a45](figures/compute_ad19e43a45.png)

![selector_ad19e43a45_088a377f](figures/selector_ad19e43a45_088a377f.png)

![network_scores_ad19e43a45_088a377f](figures/network_scores_ad19e43a45_088a377f.png)

![selector_ad19e43a45_319df13f](figures/selector_ad19e43a45_319df13f.png)

![network_scores_ad19e43a45_319df13f](figures/network_scores_ad19e43a45_319df13f.png)

![selector_ad19e43a45_75e58b7d](figures/selector_ad19e43a45_75e58b7d.png)

![network_scores_ad19e43a45_75e58b7d](figures/network_scores_ad19e43a45_75e58b7d.png)

![selector_ad19e43a45_d468a78f](figures/selector_ad19e43a45_d468a78f.png)

![network_scores_ad19e43a45_d468a78f](figures/network_scores_ad19e43a45_d468a78f.png)

![selector_ad19e43a45_95b1590e](figures/selector_ad19e43a45_95b1590e.png)

![network_scores_ad19e43a45_95b1590e](figures/network_scores_ad19e43a45_95b1590e.png)

![selector_ad19e43a45_57e1c005](figures/selector_ad19e43a45_57e1c005.png)

![network_scores_ad19e43a45_57e1c005](figures/network_scores_ad19e43a45_57e1c005.png)

![selector_ad19e43a45_5f2b7b63](figures/selector_ad19e43a45_5f2b7b63.png)

![network_scores_ad19e43a45_5f2b7b63](figures/network_scores_ad19e43a45_5f2b7b63.png)

![selector_ad19e43a45_d3e8838e](figures/selector_ad19e43a45_d3e8838e.png)

![network_scores_ad19e43a45_d3e8838e](figures/network_scores_ad19e43a45_d3e8838e.png)

## Reproduce and inspect

The CSV files retain per-seed values. `report.json` contains comparison details, exact paired seeds, and source-file hashes. `integrity.json` hashes every generated artifact. Check the run configs, deviations, data manifests, tuning selection, and completeness of the intended experiment matrix before making a research claim.

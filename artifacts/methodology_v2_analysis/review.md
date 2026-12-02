# Methodology study review

Validated 240 completed runs. Primary comparison: `nb2_marginal_shared` versus `nb2_original` on `synthetic_irregular`.

Primary cumulative pseudo-regret reduction (original minus candidate): **145.828**, paired bootstrap interval **[-3.7245427034931358, 345.91126119934285]**; wins/ties/losses **6/0/4** across 10 seeds; exact sign p=0.753906.

A positive effect favors the candidate. The effect, interval, and sign test answer different statistical questions; no automatic submission-readiness conclusion follows. Holm adjustment covers all nonprimary final reward and regret contrasts across the input experiments/environments; post-change metrics are descriptive.

## Paired endpoints

| Environment | Candidate vs baseline | Endpoint | Mean benefit | Interval | Wins/ties/losses | Holm secondary p |
|---|---|---|---:|---|---|---:|
| synthetic_irregular | linucb vs nb2_original | regret | 1423.4566 | [1208.5017296536146, 1672.405181292952] | 10/0/0 | 0.115234375 |
| synthetic_irregular | linucb vs nb2_original | reward | 1397.4000 | [1187.3875000000003, 1635.8075] | 10/0/0 | 0.115234375 |
| synthetic_irregular | linucb vs nb2_original | post_change_regret_rate | 0.0481 | [0.038338447478381714, 0.0615209803378872] | 10/0/0 | None |
| synthetic_irregular | nb2_discounted vs nb2_original | regret | -112.3263 | [-288.02596390687785, 62.79329650685253] | 4/0/6 | 1.0 |
| synthetic_irregular | nb2_discounted vs nb2_original | reward | -125.6000 | [-305.5025, 54.90499999999992] | 3/0/7 | 1.0 |
| synthetic_irregular | nb2_discounted vs nb2_original | post_change_regret_rate | -0.0044 | [-0.01525904579148398, 0.006817183783439093] | 5/0/5 | None |
| synthetic_irregular | nb2_marginal vs nb2_original | regret | 178.8442 | [-8.472346002163517, 425.7984137738241] | 6/0/4 | 1.0 |
| synthetic_irregular | nb2_marginal vs nb2_original | reward | 164.1000 | [-38.5, 421.10499999999996] | 5/0/5 | 1.0 |
| synthetic_irregular | nb2_marginal vs nb2_original | post_change_regret_rate | 0.0058 | [-0.008638352176924713, 0.022617066580291837] | 6/0/4 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | regret | 145.8284 | [-3.7245427034931358, 345.91126119934285] | 6/0/4 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | reward | 165.1000 | [24.7, 372.8074999999999] | 8/0/2 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | post_change_regret_rate | 0.0034 | [-0.009846178022917238, 0.018466546574836262] | 6/0/4 | None |
| synthetic_irregular | nb2_shared vs nb2_original | regret | 88.0681 | [-54.821385523613614, 250.18930370702006] | 4/0/6 | 1.0 |
| synthetic_irregular | nb2_shared vs nb2_original | reward | 78.1000 | [-83.30249999999998, 253.20499999999993] | 4/0/6 | 1.0 |
| synthetic_irregular | nb2_shared vs nb2_original | post_change_regret_rate | 0.0045 | [-0.009857848842539606, 0.017777401823815136] | 6/0/4 | None |
| synthetic_irregular | nb2_uniform vs nb2_original | regret | -475.7264 | [-701.2108186587379, -260.6461655065664] | 0/0/10 | 0.115234375 |
| synthetic_irregular | nb2_uniform vs nb2_original | reward | -468.3000 | [-691.5074999999999, -253.49500000000006] | 1/0/9 | 0.98828125 |
| synthetic_irregular | nb2_uniform vs nb2_original | post_change_regret_rate | -0.0232 | [-0.03578711108847572, -0.011147100100177167] | 1/0/9 | None |
| synthetic_irregular | nb2_uniform_marginal vs nb2_original | regret | -145.2933 | [-395.67589900001155, 197.1269568580285] | 2/0/8 | 1.0 |
| synthetic_irregular | nb2_uniform_marginal vs nb2_original | reward | -127.9000 | [-384.9025, 213.20749999999987] | 1/0/9 | 0.98828125 |
| synthetic_irregular | nb2_uniform_marginal vs nb2_original | post_change_regret_rate | -0.0069 | [-0.022830304529886276, 0.013061307003540173] | 3/0/7 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | regret | -33.0157 | [-183.05266698390338, 104.95121040639653] | 5/0/5 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | reward | 1.0000 | [-144.40249999999997, 146.91749999999976] | 6/0/4 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | post_change_regret_rate | -0.0025 | [-0.008695363968336995, 0.0032948986220319365] | 5/0/5 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_shared | regret | 57.7603 | [-102.45251257165883, 215.1975185989584] | 6/0/4 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_shared | reward | 87.0000 | [-69.50749999999994, 246.2] | 7/0/3 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_shared | post_change_regret_rate | -0.0011 | [-0.014363472862781229, 0.011135672139999098] | 6/0/4 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_uniform_marginal | regret | 291.1218 | [124.7152011788796, 448.89881320769143] | 9/0/1 | 0.98828125 |
| synthetic_irregular | nb2_marginal_shared vs nb2_uniform_marginal | reward | 293.0000 | [128.69750000000002, 466.6074999999999] | 9/0/1 | 0.98828125 |
| synthetic_irregular | nb2_marginal_shared vs nb2_uniform_marginal | post_change_regret_rate | 0.0103 | [-9.633955999385471e-05, 0.020560412498947328] | 7/0/3 | None |
| synthetic_permutation | linucb vs nb2_original | regret | 985.0428 | [788.5796855744418, 1173.844997850496] | 10/0/0 | 0.115234375 |
| synthetic_permutation | linucb vs nb2_original | reward | 1006.7000 | [816.0, 1186.2025] | 10/0/0 | 0.115234375 |
| synthetic_permutation | linucb vs nb2_original | post_change_regret_rate | -0.0025 | [-0.02011647262519309, 0.01682410548964589] | 4/0/6 | None |
| synthetic_permutation | nb2_discounted vs nb2_original | regret | -184.0991 | [-291.97739755538436, -92.75231978401374] | 0/0/10 | 0.115234375 |
| synthetic_permutation | nb2_discounted vs nb2_original | reward | -174.1000 | [-317.2025, -51.2] | 1/0/9 | 0.98828125 |
| synthetic_permutation | nb2_discounted vs nb2_original | post_change_regret_rate | -0.0074 | [-0.01816664231510592, 0.0023836434437340087] | 4/0/6 | None |
| synthetic_permutation | nb2_marginal vs nb2_original | regret | 319.7302 | [163.18754671633752, 497.64164989674634] | 10/0/0 | 0.115234375 |
| synthetic_permutation | nb2_marginal vs nb2_original | reward | 342.4000 | [199.49500000000003, 500.70249999999993] | 10/0/0 | 0.115234375 |
| synthetic_permutation | nb2_marginal vs nb2_original | post_change_regret_rate | 0.0116 | [-0.0020774467096282695, 0.02631209727294059] | 8/0/2 | None |
| synthetic_permutation | nb2_marginal_shared vs nb2_original | regret | 332.7769 | [116.00567951981233, 566.1240755932201] | 9/0/1 | 0.98828125 |
| synthetic_permutation | nb2_marginal_shared vs nb2_original | reward | 340.8000 | [116.29500000000004, 577.1025] | 8/0/2 | 1.0 |
| synthetic_permutation | nb2_marginal_shared vs nb2_original | post_change_regret_rate | 0.0129 | [-0.003984644945467631, 0.03163693898721544] | 7/0/3 | None |
| synthetic_permutation | nb2_shared vs nb2_original | regret | -31.7742 | [-206.41410568030958, 130.06857456861607] | 5/0/5 | 1.0 |
| synthetic_permutation | nb2_shared vs nb2_original | reward | -14.3000 | [-196.40249999999997, 157.60249999999996] | 5/0/5 | 1.0 |
| synthetic_permutation | nb2_shared vs nb2_original | post_change_regret_rate | -0.0063 | [-0.016321807353493076, 0.004674657360010447] | 4/0/6 | None |
| synthetic_permutation | nb2_uniform vs nb2_original | regret | -401.3000 | [-625.8684920209387, -209.90257699707666] | 1/0/9 | 0.98828125 |
| synthetic_permutation | nb2_uniform vs nb2_original | reward | -385.7000 | [-611.7, -184.79000000000016] | 1/0/9 | 0.98828125 |
| synthetic_permutation | nb2_uniform vs nb2_original | post_change_regret_rate | -0.0152 | [-0.03154362844186969, 0.002639289613399338] | 2/0/8 | None |
| synthetic_permutation | nb2_uniform_marginal vs nb2_original | regret | -177.0418 | [-292.77463533526213, -68.22468688098708] | 1/0/9 | 0.98828125 |
| synthetic_permutation | nb2_uniform_marginal vs nb2_original | reward | -163.1000 | [-258.0, -58.69500000000008] | 1/0/9 | 0.98828125 |
| synthetic_permutation | nb2_uniform_marginal vs nb2_original | post_change_regret_rate | -0.0055 | [-0.026945784993821244, 0.018795943077326707] | 3/0/7 | None |
| synthetic_permutation | nb2_marginal_shared vs nb2_marginal | regret | 13.0466 | [-177.21533071231008, 190.3181490877397] | 6/0/4 | 1.0 |
| synthetic_permutation | nb2_marginal_shared vs nb2_marginal | reward | -1.6000 | [-209.30249999999998, 177.30249999999998] | 6/0/4 | 1.0 |
| synthetic_permutation | nb2_marginal_shared vs nb2_marginal | post_change_regret_rate | 0.0013 | [-0.006175650796847934, 0.008238792898757084] | 6/0/4 | None |
| synthetic_permutation | nb2_marginal_shared vs nb2_shared | regret | 364.5511 | [92.65737940344383, 685.3596857107253] | 7/0/3 | 1.0 |
| synthetic_permutation | nb2_marginal_shared vs nb2_shared | reward | 355.1000 | [68.59500000000004, 689.5074999999999] | 7/0/3 | 1.0 |
| synthetic_permutation | nb2_marginal_shared vs nb2_shared | post_change_regret_rate | 0.0192 | [0.002718109759137388, 0.03881820601758766] | 7/0/3 | None |
| synthetic_permutation | nb2_marginal_shared vs nb2_uniform_marginal | regret | 509.8187 | [271.0787313651071, 759.973630904486] | 9/0/1 | 0.98828125 |
| synthetic_permutation | nb2_marginal_shared vs nb2_uniform_marginal | reward | 503.9000 | [258.3825000000001, 754.8049999999998] | 9/0/1 | 0.98828125 |
| synthetic_permutation | nb2_marginal_shared vs nb2_uniform_marginal | post_change_regret_rate | 0.0183 | [0.0009840186110934457, 0.037446714790373974] | 8/0/2 | None |
| synthetic_stationary | linucb vs nb2_original | regret | 2475.3530 | [1994.7016188818752, 2906.4858669580217] | 10/0/0 | 0.115234375 |
| synthetic_stationary | linucb vs nb2_original | reward | 2481.9000 | [2026.5974999999999, 2896.4] | 10/0/0 | 0.115234375 |
| synthetic_stationary | nb2_discounted vs nb2_original | regret | -367.5832 | [-603.6394493300676, -172.88172014927244] | 1/0/9 | 0.98828125 |
| synthetic_stationary | nb2_discounted vs nb2_original | reward | -383.5000 | [-611.2, -184.79750000000004] | 1/0/9 | 0.98828125 |
| synthetic_stationary | nb2_marginal vs nb2_original | regret | 432.6488 | [39.04503609429042, 815.7191741746523] | 8/0/2 | 1.0 |
| synthetic_stationary | nb2_marginal vs nb2_original | reward | 426.3000 | [33.39250000000006, 809.5099999999999] | 8/0/2 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_original | regret | 452.7285 | [-123.30595350562632, 1001.4427420957741] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_original | reward | 455.2000 | [-114.90749999999994, 1005.6049999999999] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_shared vs nb2_original | regret | 181.4343 | [-52.95740424801678, 532.1149364214205] | 5/0/5 | 1.0 |
| synthetic_stationary | nb2_shared vs nb2_original | reward | 186.0000 | [-32.9, 503.0124999999998] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_uniform vs nb2_original | regret | -680.0313 | [-1087.5272026429686, -366.17547033970277] | 0/0/10 | 0.115234375 |
| synthetic_stationary | nb2_uniform vs nb2_original | reward | -687.3000 | [-1094.2075, -367.88750000000016] | 1/0/9 | 0.98828125 |
| synthetic_stationary | nb2_uniform_marginal vs nb2_original | regret | -535.6192 | [-1297.6940099125552, 86.92590332798359] | 4/0/6 | 1.0 |
| synthetic_stationary | nb2_uniform_marginal vs nb2_original | reward | -543.5000 | [-1323.8224999999998, 103.9074999999999] | 4/0/6 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_marginal | regret | 20.0797 | [-349.12760664738596, 305.7473080571998] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_marginal | reward | 28.9000 | [-340.5025, 323.80499999999995] | 7/0/3 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_shared | regret | 271.2942 | [-235.53916397448944, 754.4231861228798] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_shared | reward | 269.2000 | [-225.6324999999997, 749.0024999999999] | 6/0/4 | 1.0 |
| synthetic_stationary | nb2_marginal_shared vs nb2_uniform_marginal | regret | 988.3477 | [662.7518350800698, 1314.0496351726922] | 10/0/0 | 0.115234375 |
| synthetic_stationary | nb2_marginal_shared vs nb2_uniform_marginal | reward | 998.7000 | [682.7, 1328.8049999999998] | 10/0/0 | 0.115234375 |

## Descriptive factorial interactions

Regret interaction = marginal + shared - combined - original. Reward interaction = combined - marginal - shared + original. Positive indicates super-additive benefit on the additive endpoint scale. These are paired across the same seed; intervals are descriptive and not part of the Holm endpoint family. This interaction does not identify a unique mechanism from trajectory diagnostics.

| Environment | Metric | Mean interaction | Descriptive interval |
|---|---|---:|---|
| synthetic_irregular | regret | -121.0838 | [-380.0665695150992, 124.20568292893492] |
| synthetic_irregular | reward | -77.1000 | [-349.5025, 187.80249999999998] |
| synthetic_permutation | regret | 44.8208 | [-199.15746951704958, 292.71314687349616] |
| synthetic_permutation | reward | 12.7000 | [-249.00749999999994, 275.70999999999987] |
| synthetic_stationary | regret | -161.3546 | [-600.6597054435856, 216.99092261300245] |
| synthetic_stationary | reward | -157.1000 | [-564.805, 208.9149999999998] |

## Metric definitions

`per_seed.csv` reports expected-reward comparators, quarter performance, within-seed post-change windows, recovery counts, weighted/unweighted model scores, and online throughput. AUC is the sum of the cumulative curve over completed rounds divided by horizon squared; it emphasizes earlier performance. Quarters use floor(horizon/4) rounds. Learning-rate groups follow hidden-size-major, learning-rate-minor model order; weighted subgroup metrics normalize within that subgroup, while selection mass is reported separately.

All snapshot means give equal weight to saved samples. They are not estimates from independently replicated time steps. Expected regret is evaluator-only. Negative expected reward minus best-fixed-action is possible and is distinct from dynamic pseudo-regret.

## Limits

- This fixed diagnostic study is not a full historical reproduction, globally tuned comparison, or novelty certificate.
- Snapshots are pre-update, context-specific and equally sample-weighted; trajectory differences are not counterfactual causal gains.
- bank_approximation_gap measures current greedy-action coverage of the bank, not irreducible architecture approximation error.
- Effective model count here is inverse Simpson 1/sum(p^2), unlike exp(entropy) in the older audit.
- Brier excess compares predicted means to evaluator conditional means; it is not a reliability diagram or proof of uncertainty calibration.
- IPS second moments concern scalar inverse-propensity weights; they do not equal gradient variance. Compare methods' update weighting explicitly.
- The inverse-weight second-moment ratio is not a gradient-variance ratio.
- Exploration cost may be negative; only the complete gap decomposition equals policy expected regret.
- Recovery means condition on observed recovery; censored and inapplicable events remain separately counted.
- Holm correction covers nonprimary final reward/regret contrasts only; post-change contrasts and mechanism metrics are descriptive. Bootstrap intervals are unadjusted.
- With ten non-tied seeds the smallest exact two-sided sign p is 2/2^10=0.001953125. In the planned 59-test Holm family, the first 0.05/59 threshold is approximately 0.00084746, so no secondary test can reject at 0.05 even with ten wins. This low-power limitation does not change the frozen family or the single primary contrast; retain effect sizes and descriptive intervals and plan a larger independent cohort.
- Exact sign tests ignore ties and test sign balance, not the mean-effect null tested implicitly by some other procedures.
- Original final-evaluation seeds100..102 were inspected during design; this study uses its recorded new seeds and remains a diagnostic follow-up.

## Figures

![regret_curves_0.png](regret_curves_0.png)
![regret_curves_1.png](regret_curves_1.png)
![regret_curves_2.png](regret_curves_2.png)
![paired_regret_benefits.png](paired_regret_benefits.png)
![snapshot_gap_components.png](snapshot_gap_components.png)

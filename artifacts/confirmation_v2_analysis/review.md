# Methodology study review

Validated 160 completed runs. Primary comparison: `nb2_marginal_shared` versus `nb2_original` on `synthetic_irregular`.

Primary cumulative pseudo-regret reduction (original minus candidate): **366.517**, paired bootstrap interval **[265.6654971777424, 463.59301431410574]**; wins/ties/losses **18/0/2** across 20 seeds; exact sign p=0.000402451.

A positive effect favors the candidate. The effect, interval, and sign test answer different statistical questions; no automatic submission-readiness conclusion follows. Holm adjustment covers all nonprimary final reward and regret contrasts across the input experiments/environments; post-change metrics are descriptive.

## Paired endpoints

| Environment | Candidate vs baseline | Endpoint | Mean benefit | Interval | Wins/ties/losses | Holm secondary p |
|---|---|---|---:|---|---|---:|
| synthetic_irregular | linucb vs nb2_original | regret | 1190.6444 | [1077.546737713324, 1305.673772926469] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_irregular | linucb vs nb2_original | reward | 1199.7500 | [1085.35, 1316.45625] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_irregular | linucb vs nb2_original | post_change_regret_rate | 0.0388 | [0.03219568993893574, 0.04589460190339934] | 20/0/0 | None |
| synthetic_irregular | nb2_marginal vs nb2_original | regret | 322.4087 | [193.1944994349772, 447.5610244710727] | 18/0/2 | 0.002414703369140625 |
| synthetic_irregular | nb2_marginal vs nb2_original | reward | 339.4500 | [212.55, 462.60375] | 18/0/2 | 0.002414703369140625 |
| synthetic_irregular | nb2_marginal vs nb2_original | post_change_regret_rate | 0.0157 | [0.0076040155627630935, 0.02369878240796518] | 17/0/3 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | regret | 366.5167 | [265.6654971777424, 463.59301431410574] | 18/0/2 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | reward | 362.0000 | [261.4975, 456.20124999999996] | 19/0/1 | 0.0003604888916015625 |
| synthetic_irregular | nb2_marginal_shared vs nb2_original | post_change_regret_rate | 0.0184 | [0.012597750972172035, 0.024332148059205687] | 17/0/3 | None |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | regret | 44.1080 | [-31.824091442878593, 119.69225739878634] | 11/0/9 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | reward | 22.5500 | [-51.8, 96.10374999999993] | 10/0/10 | 1.0 |
| synthetic_irregular | nb2_marginal_shared vs nb2_marginal | post_change_regret_rate | 0.0028 | [-0.0024563788945003084, 0.007925339556344032] | 11/0/9 | None |
| synthetic_stationary | linucb vs nb2_original | regret | 2001.8504 | [1809.7488625063097, 2189.456926476202] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_stationary | linucb vs nb2_original | reward | 2008.3500 | [1807.19625, 2208.55] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_stationary | nb2_marginal vs nb2_original | regret | 306.3238 | [204.3346933205456, 411.760567399205] | 19/0/1 | 0.0003604888916015625 |
| synthetic_stationary | nb2_marginal vs nb2_original | reward | 320.2000 | [208.45, 436.65124999999995] | 19/0/1 | 0.0003604888916015625 |
| synthetic_stationary | nb2_marginal_shared vs nb2_original | regret | 374.9563 | [262.0841978086971, 490.5543508042127] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_stationary | nb2_marginal_shared vs nb2_original | reward | 378.5500 | [265.24875000000003, 494.50124999999997] | 20/0/0 | 2.86102294921875e-05 |
| synthetic_stationary | nb2_marginal_shared vs nb2_marginal | regret | 68.6325 | [4.888417643438148, 128.71392887620684] | 15/0/5 | 0.165557861328125 |
| synthetic_stationary | nb2_marginal_shared vs nb2_marginal | reward | 58.3500 | [-4.1, 116.55124999999998] | 15/0/5 | 0.165557861328125 |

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
![paired_regret_benefits.png](paired_regret_benefits.png)
![snapshot_gap_components.png](snapshot_gap_components.png)

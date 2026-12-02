# Exploratory sensitivity review

Validated 180 runs. This is a diagnostic follow-up, not confirmation of a chosen setting.

## Matched original versus combined

| Environment | Epsilon | LR multiplier | Regret reduction | Interval | Wins/ties/losses | Holm p |
|---|---:|---:|---:|---|---|---:|
| synthetic_irregular | 0.005 | 0.1 | 160.055 | [-29.81226700440308, 334.52124936886645] | 6/0/4 | 1.0 |
| synthetic_irregular | 0.005 | 1.0 | 50.334 | [-122.39396273430717, 218.61299879501297] | 5/0/5 | 1.0 |
| synthetic_irregular | 0.05 | 0.1 | 397.796 | [306.9488475032424, 533.8111099097584] | 10/0/0 | 0.078125 |
| synthetic_irregular | 0.05 | 1.0 | 260.264 | [131.8976322707086, 373.2693665198861] | 9/0/1 | 0.666015625 |
| synthetic_stationary | 0.005 | 0.1 | 353.283 | [197.91979573286773, 535.8644237403829] | 10/0/0 | 0.078125 |
| synthetic_stationary | 0.005 | 1.0 | 211.093 | [-55.274418797616725, 438.5478031732252] | 7/0/3 | 1.0 |
| synthetic_stationary | 0.05 | 0.1 | 626.796 | [576.4916236350177, 680.5200344221145] | 10/0/0 | 0.078125 |
| synthetic_stationary | 0.05 | 1.0 | 694.933 | [558.5447417573982, 832.2116614676587] | 10/0/0 | 0.078125 |

`paired_contrasts.csv` also reports changes to the original algorithm under each setting and differences-in-differences relative to the original setting. `per_seed.csv` retains each replicate; `cell_means.csv` includes saturation, prediction error, regret components, and compute.

## Limits

- Exploratory follow-up designed after the first study; fresh seeds do not make the selected study design confirmatory.
- All four settings are reported. A configuration chosen from these results requires a separate locked evaluation cohort; it is not a confirmed best configuration.
- Every comparison is paired within environment and seed. Positive effects mean regret/saturation reduction or reward/throughput increase.
- DID is the combined-original benefit at a setting minus that benefit at epsilon=.005, LR multiplier=1; it is descriptive effect modification, not a separate mechanistic proof.
- The Holm family contains all final reward/regret matched, original-setting-change and DID contrasts; saturation/throughput contrasts are descriptive.
- Epsilon-by-learning-rate interactions are descriptive: signed endpoint(both changes)-endpoint(epsilon only)-endpoint(rate only)+endpoint(reference), separately for each algorithm; they are not additional adjusted discoveries.
- Bootstrap intervals are unadjusted paired-seed percentile intervals. Exact sign tests target sign balance, not the mean-effect null.
- Sparse saturation and regret decomposition describe each learner's own evolving bank; current greedy-action coverage gaps are not irreducible architecture error.
- Runtime includes online diagnostic/checkpoint overhead and is machine-specific. Unequal method cost remains part of the comparison.

## Figures

![sensitivity_0.png](sensitivity_0.png)
![sensitivity_1.png](sensitivity_1.png)

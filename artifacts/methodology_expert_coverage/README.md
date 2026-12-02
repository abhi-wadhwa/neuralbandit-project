# Expert coverage and attainable selector comparisons

**Post-hoc descriptive analysis.** The context-dependent expert oracle is not the same comparator as the best fixed expert.

`V_tm` is each current expert's greedy-action expected reward. The decomposition is:

`policy regret = coverage gap + context-specialist gap + fixed-expert selection gap + signed exploration cost`.

Context-specialist gap also includes temporal variation of the evolving bank; fixed-expert selection gap can be negative.

Analyzed 210 completed neural runs, with paired whole seeds and regular-grid snapshots only.

| Environment | Method | Seeds | Coverage gap | Specialist gap | Fixed-expert gap | Total opportunity gap | Specialist/opportunity |
|---|---|---:|---:|---:|---:|---:|---:|
| synthetic_irregular | nb2_discounted | 10 | 0.0644 | 0.1385 | 0.0231 | 0.1616 | 85.7% |
| synthetic_irregular | nb2_marginal | 10 | 0.0283 | 0.1610 | 0.0213 | 0.1822 | 88.3% |
| synthetic_irregular | nb2_marginal_shared | 10 | 0.0239 | 0.1694 | 0.0195 | 0.1888 | 89.7% |
| synthetic_irregular | nb2_original | 10 | 0.0756 | 0.1256 | 0.0216 | 0.1472 | 85.3% |
| synthetic_irregular | nb2_shared | 10 | 0.0652 | 0.1343 | 0.0151 | 0.1494 | 89.9% |
| synthetic_irregular | nb2_uniform | 10 | 0.0644 | 0.1388 | 0.0420 | 0.1808 | 76.8% |
| synthetic_irregular | nb2_uniform_marginal | 10 | 0.0245 | 0.1643 | 0.0380 | 0.2023 | 81.2% |
| synthetic_permutation | nb2_discounted | 10 | 0.0580 | 0.1149 | 0.0231 | 0.1380 | 83.3% |
| synthetic_permutation | nb2_marginal | 10 | 0.0244 | 0.1234 | 0.0246 | 0.1480 | 83.4% |
| synthetic_permutation | nb2_marginal_shared | 10 | 0.0179 | 0.1327 | 0.0206 | 0.1533 | 86.6% |
| synthetic_permutation | nb2_original | 10 | 0.0622 | 0.1143 | 0.0129 | 0.1271 | 89.9% |
| synthetic_permutation | nb2_shared | 10 | 0.0611 | 0.1170 | 0.0119 | 0.1289 | 90.8% |
| synthetic_permutation | nb2_uniform | 10 | 0.0634 | 0.1140 | 0.0306 | 0.1446 | 78.8% |
| synthetic_permutation | nb2_uniform_marginal | 10 | 0.0206 | 0.1311 | 0.0458 | 0.1769 | 74.1% |
| synthetic_stationary | nb2_discounted | 10 | 0.0497 | 0.0862 | 0.0390 | 0.1252 | 68.8% |
| synthetic_stationary | nb2_marginal | 10 | 0.0177 | 0.0893 | 0.0268 | 0.1160 | 76.9% |
| synthetic_stationary | nb2_marginal_shared | 10 | 0.0152 | 0.0923 | 0.0261 | 0.1184 | 78.0% |
| synthetic_stationary | nb2_original | 10 | 0.0527 | 0.0811 | 0.0207 | 0.1018 | 79.7% |
| synthetic_stationary | nb2_shared | 10 | 0.0439 | 0.0820 | 0.0195 | 0.1015 | 80.8% |
| synthetic_stationary | nb2_uniform | 10 | 0.0582 | 0.0802 | 0.0509 | 0.1311 | 61.2% |
| synthetic_stationary | nb2_uniform_marginal | 10 | 0.0170 | 0.0904 | 0.0762 | 0.1666 | 54.2% |

## Interpretation limits

- Current expert opportunity comparator can select a different expert using hidden expected rewards at every context.
- Context-specialist gap combines contextual specialization and temporal variation of the evolving experts; it is not a pure measure of contextual gating benefit.
- Fixed expert hindsight benchmark is optimistic and chosen on these same sparse snapshots; no independent expert-selection validation.
- Each method's bank evolves on its own action/feedback trajectory. These are not independently trained counterfactual experts.
- Means cover sampled contexts only; irregular regime boundaries and changing functions prevent interpreting them as exact full-round averages.
- Per-regime best expert may change by regime, using evaluator-only boundaries. This is a descriptive oracle, not information available to learners.
- Bootstrap intervals are exploratory pointwise paired-seed intervals without multiplicity correction or confirmatory significance claims.
- A negative fixed-expert selection gap can make the specialist fraction exceed one; this is not an error or a bounded attribution percentage.

`per_regime.csv` repeats the decomposition inside each observed regime. `regime_aggregates.csv` keeps seed counts explicit; late irregular regimes can have fewer seeds. `paired_differences.csv` compares run-level metrics with original NB2. Positive gap differences mean more gap, not better performance. No individual snapshot is treated as an independent replicate.

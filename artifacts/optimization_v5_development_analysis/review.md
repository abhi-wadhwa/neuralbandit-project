# V5 development committee efficiency study

Completed 80 runs / 800,000 rounds.

Selected candidate: **three_rates**; eligible: **True**. Selection uses equal-task regret, not runtime.

| Task | Method | Mean regret | Mean seconds | Members | Reward parameters |
|---|---|---:|---:|---:|---:|
| aggregate | full15_unweighted | 1633.683 | 3.989 | 15 | 79821 |
| aggregate | single25 | 2052.506 | 1.371 | 1 | 3675 |
| aggregate | three_rates | 1559.296 | 1.550 | 3 | 11025 |
| aggregate | three_widths | 1829.725 | 2.273 | 3 | 19110 |
| synthetic_irregular_default | full15_unweighted | 1554.939 | 3.982 | 15 | 79821 |
| synthetic_irregular_default | single25 | 1863.860 | 1.389 | 1 | 3675 |
| synthetic_irregular_default | three_rates | 1504.509 | 1.532 | 3 | 11025 |
| synthetic_irregular_default | three_widths | 1686.498 | 2.284 | 3 | 19110 |
| synthetic_irregular_high | full15_unweighted | 2447.046 | 3.913 | 15 | 79821 |
| synthetic_irregular_high | single25 | 2937.784 | 1.368 | 1 | 3675 |
| synthetic_irregular_high | three_rates | 2335.106 | 1.560 | 3 | 11025 |
| synthetic_irregular_high | three_widths | 2754.252 | 2.281 | 3 | 19110 |
| synthetic_stationary_default | full15_unweighted | 975.184 | 4.112 | 15 | 79821 |
| synthetic_stationary_default | single25 | 1344.947 | 1.358 | 1 | 3675 |
| synthetic_stationary_default | three_rates | 934.835 | 1.515 | 3 | 11025 |
| synthetic_stationary_default | three_widths | 1085.583 | 2.260 | 3 | 19110 |
| synthetic_stationary_high | full15_unweighted | 1557.564 | 3.948 | 15 | 79821 |
| synthetic_stationary_high | single25 | 2063.431 | 1.368 | 1 | 3675 |
| synthetic_stationary_high | three_rates | 1462.735 | 1.592 | 3 | 11025 |
| synthetic_stationary_high | three_widths | 1792.566 | 2.266 | 3 | 19110 |

## Limits

- Bank size changes also change initialization and sampled-model decisions; total algorithm contrast, not isolated removal of fixed members.
- Development10k and confirmation20k horizons were fixed before development outcomes; cannot pool phases.
- Aggregate inference resamples whole seeds with four task outcomes kept together; task contrasts are secondary.
- Shared-host elapsed time includes diagnostics and contention; exact parameter count does not equal measured process memory.
- LinUCB parameter count lists reward coefficients, excluding its covariance state; no apples-to-apples resident-memory claim.
- No new regret guarantee, calibrated uncertainty, modern neural baseline, real-data optimization claim or general superiority follows.

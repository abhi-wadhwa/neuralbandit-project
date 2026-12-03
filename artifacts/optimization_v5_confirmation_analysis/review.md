# V5 confirmation committee efficiency study

Completed 160 runs / 3,200,000 rounds.

Primary equal-task seed-mean regret reduction: **142.634**,95%CI[14.656,250.055],sign p=0.109375; frozen rule supported: **False**.

| Task | Method | Mean regret | Mean seconds | Members | Reward parameters |
|---|---|---:|---:|---:|---:|
| aggregate | full15_unweighted | 3210.671 | 7.928 | 15 | 79821 |
| aggregate | three_rates | 3068.037 | 2.954 | 3 | 11025 |
| aggregate | nb2_original_matched | 4509.153 | 8.200 | 15 | 79821 |
| aggregate | linucb | 2246.782 | 1.141 | 0 | 147 |
| synthetic_irregular_default | full15_unweighted | 3118.746 | 7.838 | 15 | 79821 |
| synthetic_irregular_default | three_rates | 2959.936 | 2.932 | 3 | 11025 |
| synthetic_irregular_default | nb2_original_matched | 4131.179 | 8.647 | 15 | 79821 |
| synthetic_irregular_default | linucb | 2889.083 | 1.129 | 0 | 147 |
| synthetic_irregular_high | full15_unweighted | 4849.350 | 7.822 | 15 | 79821 |
| synthetic_irregular_high | three_rates | 4728.655 | 2.962 | 3 | 11025 |
| synthetic_irregular_high | nb2_original_matched | 6453.691 | 8.088 | 15 | 79821 |
| synthetic_irregular_high | linucb | 4075.162 | 1.177 | 0 | 147 |
| synthetic_stationary_default | full15_unweighted | 1917.689 | 8.045 | 15 | 79821 |
| synthetic_stationary_default | three_rates | 1746.311 | 2.963 | 3 | 11025 |
| synthetic_stationary_default | nb2_original_matched | 3048.790 | 7.928 | 15 | 79821 |
| synthetic_stationary_default | linucb | 671.352 | 1.133 | 0 | 147 |
| synthetic_stationary_high | full15_unweighted | 2956.897 | 8.009 | 15 | 79821 |
| synthetic_stationary_high | three_rates | 2837.245 | 2.958 | 3 | 11025 |
| synthetic_stationary_high | nb2_original_matched | 4402.952 | 8.137 | 15 | 79821 |
| synthetic_stationary_high | linucb | 1351.531 | 1.127 | 0 | 147 |

## Limits

- Bank size changes also change initialization and sampled-model decisions; total algorithm contrast, not isolated removal of fixed members.
- Development10k and confirmation20k horizons were fixed before development outcomes; cannot pool phases.
- Aggregate inference resamples whole seeds with four task outcomes kept together; task contrasts are secondary.
- Shared-host elapsed time includes diagnostics and contention; exact parameter count does not equal measured process memory.
- LinUCB parameter count lists reward coefficients, excluding its covariance state; no apples-to-apples resident-memory claim.
- No new regret guarantee, calibrated uncertainty, modern neural baseline, real-data optimization claim or general superiority follows.

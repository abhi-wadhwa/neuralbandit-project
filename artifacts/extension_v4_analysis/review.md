# V4 direct comparison and broader evaluation

Completed 600 fixed runs / 18,000,000 rounds. No V4 outcome selected settings or altered the protocol.

Primary original-minus-UNW irregular/default benefit: 919.267 (22.36%), 95% paired interval [815.175, 1036.064], 20/20 wins; sign p=1.9073e-06; support rule=True.

| Task | Control | UNW benefit | Relative benefit | 95% interval | Wins | Sign p / secondary Holm p |
|---|---|---:|---:|---|---:|---:|
| covtype_abrupt_extension | nb2_original | 2042.50 | 7.19% | [1766.34, 2317.77] | 20/20 | 4.387e-05 |
| covtype_abrupt_extension | v2_marginal | -1428.60 | -5.73% | [-1592.25, -1254.42] | 0/20 | 4.387e-05 |
| covtype_abrupt_extension | normalized_mse | 1333.80 | 4.82% | [1148.59, 1524.00] | 20/20 | 4.387e-05 |
| covtype_abrupt_extension | linucb | 2581.55 | 8.92% | [2394.80, 2775.46] | 20/20 | 4.387e-05 |
| covtype_stationary_extension | nb2_original | 3720.45 | 16.30% | [3540.75, 3904.55] | 20/20 | 4.387e-05 |
| covtype_stationary_extension | v2_marginal | 550.35 | 2.80% | [467.05, 641.05] | 20/20 | 4.387e-05 |
| covtype_stationary_extension | normalized_mse | 2268.85 | 10.61% | [2124.15, 2412.05] | 20/20 | 4.387e-05 |
| covtype_stationary_extension | linucb | -3637.60 | -23.51% | [-3703.26, -3574.30] | 0/20 | 4.387e-05 |
| synthetic_irregular_default | nb2_original | 919.27 | 22.36% | [815.17, 1036.06] | 20/20 | 1.907e-06 |
| synthetic_irregular_default | v2_marginal | 660.41 | 17.14% | [572.16, 755.46] | 20/20 | 4.387e-05 |
| synthetic_irregular_default | normalized_mse | 736.48 | 18.75% | [626.28, 868.49] | 20/20 | 4.387e-05 |
| synthetic_irregular_default | linucb | -298.42 | -10.31% | [-405.62, -187.62] | 2/20 | 0.0004025 |
| synthetic_irregular_high | nb2_original | 1562.14 | 24.32% | [1460.34, 1673.93] | 20/20 | 4.387e-05 |
| synthetic_irregular_high | v2_marginal | 1134.44 | 18.92% | [1035.14, 1232.96] | 20/20 | 4.387e-05 |
| synthetic_irregular_high | normalized_mse | 1354.18 | 21.79% | [1301.34, 1413.23] | 20/20 | 4.387e-05 |
| synthetic_irregular_high | linucb | -752.72 | -18.32% | [-855.76, -647.66] | 0/20 | 4.387e-05 |
| synthetic_stationary_default | nb2_original | 1080.88 | 35.64% | [971.75, 1192.17] | 20/20 | 4.387e-05 |
| synthetic_stationary_default | v2_marginal | 738.74 | 27.46% | [665.33, 803.46] | 20/20 | 4.387e-05 |
| synthetic_stationary_default | normalized_mse | 848.06 | 30.29% | [744.13, 952.86] | 20/20 | 4.387e-05 |
| synthetic_stationary_default | linucb | -1312.52 | -205.35% | [-1432.18, -1190.92] | 0/20 | 4.387e-05 |
| synthetic_stationary_high | nb2_original | 1637.42 | 36.60% | [1508.92, 1760.77] | 20/20 | 4.387e-05 |
| synthetic_stationary_high | v2_marginal | 990.71 | 25.89% | [892.07, 1087.52] | 20/20 | 4.387e-05 |
| synthetic_stationary_high | normalized_mse | 1237.51 | 30.38% | [1123.57, 1348.40] | 20/20 | 4.387e-05 |
| synthetic_stationary_high | linucb | -1651.10 | -139.33% | [-1738.91, -1560.02] | 0/20 | 4.387e-05 |

Positive favors UNW; negative favors the control. These outcomes compare one matched fixed setting, not each algorithm's optimally tuned performance. Preserve all negative results.

## Limitations

- Matched conditional-NB2 mechanism, not historical reference hyperparameters
- CoverType extension has 50k rounds, not source-reference2.5M
- Secondary intervals are unadjusted; Holm applies to sign tests only
- Timing includes diagnostics and shared CPU contention
- Snapshot diagnostics are descriptive, not independent replicates
- No modern neural confidence/posterior baseline is implemented

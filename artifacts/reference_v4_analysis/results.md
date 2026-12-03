# Original-reference benchmark results

Complete 100-run / 250-million-round reproduction attempt. Curves show mean and seed SD. Differences from the published outcomes are results, not grounds for changing settings.

| Environment | Method | Last-100k accuracy | Source stationary accuracy | Difference (pp) |
|---|---|---:|---:|---:|
| covtype_abrupt | banditron | 56.35% |  |  |
| covtype_abrupt | linear_cts | 64.48% |  |  |
| covtype_abrupt | linucb | 54.62% |  |  |
| covtype_abrupt | nb2_original | 56.10% |  |  |
| covtype_abrupt | nb3 | 51.65% |  |  |
| covtype_stationary | banditron | 59.48% | 0.57 | 2.477000000000007 |
| covtype_stationary | linear_cts | 71.83% | 0.73 | -1.172200000000001 |
| covtype_stationary | linucb | 72.06% | 0.72 | 0.06279999999999619 |
| covtype_stationary | nb2_original | 63.17% | 0.76 | -12.828699999999992 |
| covtype_stationary | nb3 | 62.23% | 0.73 | -10.76879999999999 |

The source classifier's per-example predictions are unavailable. The separate accuracy-offset proxy in curve_data.csv must not be called exact historical regret. See docs/reproduction_contract.md for all interpretations.

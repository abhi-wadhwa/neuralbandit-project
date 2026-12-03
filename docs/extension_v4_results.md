# V4 results and manuscript integration

All 600 planned runs completed: 18 million rounds across six tasks, five fixed methods and 20 paired seeds per task. The selected unweighted update (UNW) improves on the matched conditional-NB2 mechanism in every task. It does not establish general superiority over contextual-bandit baselines: LinUCB wins in five tasks, and marginal IPS wins on abruptly changing CoverType.

The frozen design and definitions are in [extension_v4_plan.md](extension_v4_plan.md), with the authoritative plan at `artifacts/extension_v4_plan.json`. No V4 outcome was used to select settings, stop early or change the statistical family. The source, run configurations and executed analyzer stayed frozen throughout execution.

## Complete results

Values below are mean cumulative expected pseudo-regret over 20,000 rounds for synthetic tasks and mean classification mistakes over 50,000 rounds for CoverType. Lower is better. These are different endpoints and are not pooled. Each cell averages 20 seeds; uncertainty and all paired comparisons are in the evidence files below.

| Task | Conditional NB2 | Marginal IPS | Normalized IPS | UNW | LinUCB |
|---|---:|---:|---:|---:|---:|
| Synthetic stationary, default scale | 3,032.56 | 2,690.42 | 2,799.75 | 1,951.68 | **639.17** |
| Synthetic stationary, high scale | 4,473.58 | 3,826.87 | 4,073.67 | 2,836.15 | **1,185.06** |
| Synthetic irregular, default scale | 4,111.30 | 3,852.44 | 3,928.51 | 3,192.03 | **2,893.61** |
| Synthetic irregular, high scale | 6,423.16 | 5,995.46 | 6,215.20 | 4,861.02 | **4,108.30** |
| CoverType stationary | 22,830.20 | 19,660.10 | 21,378.60 | 19,109.75 | **15,472.15** |
| CoverType abrupt | 28,407.15 | **24,936.05** | 27,698.45 | 26,364.65 | 28,946.20 |

The prespecified primary contrast is conditional NB2 minus UNW on default-scale irregular synthetic data. Its mean benefit is **919.27 expected pseudo-regret, or 22.36%**, with a paired whole-seed percentile-bootstrap 95% interval of **[815.17, 1,036.06]** and **20/20 seed wins**. The exact two-sided sign-test p-value is **1.9073e-6**. This satisfies the declared support rule. The interval concerns the mean paired benefit; the sign test concerns the probability of a positive paired difference.

UNW beats matched conditional NB2 in 20/20 seeds in each of the six tasks. Relative reductions are 35.64% and 36.60% in stationary synthetic settings, 22.36% and 24.32% in irregular synthetic settings, and 16.30% and 7.19% in stationary and abrupt CoverType. UNW also beats normalized IPS on all six tasks and marginal IPS on five tasks.

The adverse outcomes must remain visible:

- LinUCB beats UNW on all four synthetic tasks, including the stronger-nonlinearity stationary setting, and on stationary CoverType. Increasing the nonlinear term did not create a demonstrated neural advantage.
- Marginal IPS beats UNW on abrupt CoverType by 1,428.60 mistakes. Expressed using marginal IPS as the denominator, UNW has 5.73% more mistakes. The paired interval for marginal-IPS-minus-UNW is [-1,592.25, -1,254.42], with 0/20 UNW seed wins.
- UNW beats LinUCB only on abrupt CoverType: 2,581.55 fewer mistakes, an 8.92% reduction, interval [2,394.80, 2,775.46], 20/20 wins. Marginal IPS nevertheless has the lowest mean mistakes in that task.

All 23 secondary sign tests remain significant after their single prespecified Holm correction; the largest adjusted p-value is 0.0004025. Their directions differ as described above. All reported bootstrap intervals are unadjusted, not simultaneous confidence intervals. The 20 seeds are paired within each task; cross-task outcomes are not independent dataset replications.

## Interpretation and limits

The supported contribution is an update-rule simplification that improves a matched NeuralBandit2 committee under the chosen fixed extension settings, with an explicit failure boundary. The comparison uses the original conditional-update mechanism but the extension learning-rate bank and epsilon; it is separate from historical reference reproduction. These results do not compare each algorithm at its best-tuned hyperparameters, introduce a modern neural uncertainty baseline, establish calibrated uncertainty, or prove a causal explanation for the improvement.

The fixed stronger-nonlinearity setting was tested both with and without drift. The generator still alternates the declared regime-dependent nonlinear coefficient; comparing task families does not isolate drift at identical difficulty. CoverType is one fixed dataset with random stream/learner seeds, a disjoint preprocessing calibration partition and an artificial label-shift construction. Its intervals describe this randomization. The 50,000-round endpoint is a resource-bounded extension, not the 2.5-million-round historical reference, and classification mistakes are not regret against the source paper's unavailable classifier comparator.

Snapshot diagnostics show zero recorded extreme-output saturation for UNW and normalized IPS, while conditional NB2 has nonzero saturation in every task. These are descriptive observations, not proof that saturation causes the performance gap. Prediction-MSE ordering also differs from policy-performance ordering on CoverType. The existing `exploration_cost` diagnostic measures greedy-to-uniform cost; it is not an oracle-based unavoidable exploration floor. Runtime includes diagnostics and shared CPU contention and should not support strong speedup claims.

## Verified evidence and release

The analysis is at `artifacts/extension_v4_analysis/`:

- `method_means.csv`: 30 task-method groups, mean/SD endpoint, reward and descriptive diagnostics.
- `per_seed.csv`: all 600 individual outcomes.
- `paired_comparisons.csv`: all 24 UNW-control contrasts, intervals, signs and multiplicity handling.
- `curve_data.csv`, `curves.pdf`, `curves.png`: six learning-curve panels; bands are plus/minus one sample SD, not confidence intervals. The raster figure was visually inspected and has no overlapping panels or labels.
- `analysis.json`, `integrity.json`: provenance, 3,600 raw-input hashes and analysis hashes.
- `review.md`: generated complete comparison table.

`artifacts/extension_v4_validation.json` is the independent passing receipt. The verifier imports no project inference helpers and independently rechecks all 600 raw summaries and identities, 30 mean/SD groups, 24 bootstrap/sign-test contrasts, all 23 Holm adjustments and the 3,600 recorded raw-input hashes. Maximum numerical discrepancy is below 6e-11. It binds the plan, verifier and every final analysis artifact by SHA-256. All planned identities are complete and all run and postprocessing processes have exited.

The parent release workflow can export the gated archive with:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --frozen python scripts/export_followup_evidence.py extension --output dist/release-evidence-extension
```

Final analysis files and the verifier must remain unchanged unless their receipt is explicitly regenerated. This explanatory document is outside the frozen analysis artifacts. Manuscript integration should state the primary result, show every task/control, retain the LinUCB and abrupt-CoverType failures, distinguish extension from reference settings, and preserve the dataset attribution already provided in the plan.

# Fixed V4 direct comparison and broader evaluation

This study is separate from the completed V3 selection and confirmation. It adds the missing direct original-NB2 mechanism comparison and tests stronger nonlinearity and a real classification stream. It does not alter the existing methods, retune on confirmation, or claim a historical reference reproduction.

The authoritative pre-outcome record is `artifacts/extension_v4_plan.json`. It binds the 600 resolved run identities, configuration hashes, scientific source hash, analyzer and statistical family. An initial freeze is retained as `artifacts/extension_v4_initial_freeze.json`; the only pre-execution amendment corrected import formatting and the analyzer's return-value unpacking before the V4 output directory existed. No setting or statistical decision changed.

## Methods and settings

Five fixed methods are compared: conditional-update NB2, marginal IPS, normalized marginal IPS, unweighted MSE, and disjoint LinUCB. All neural methods retain the V3 bank: five widths (1, 5, 25, 50, 100), three rates (.001, .01, .1), epsilon .05, model exploration .1, no hidden/output biases, half-squared-error learning and sampled-model EXP3 feedback. LinUCB retains alpha = 1 and an intercept. Every method sees only selected-action feedback.

This isolates the update rule within the chosen extension settings. Conditional NB2 here reproduces the original mechanism with matched extension hyperparameters. Its .05 exploration and lower learning-rate bank are not the original paper's .005 and {.01,.1,1}. The separate reference work owns that historical setting.

| Task family | Horizon | Seeds | Methods | Runs | Rounds |
|---|---:|---|---:|---:|---:|
| Synthetic stationary, scale 1 | 20,000 | 8100–8119 | 5 | 100 | 2,000,000 |
| Synthetic irregular, scale 1 | 20,000 | 8100–8119 | 5 | 100 | 2,000,000 |
| Synthetic stationary, scale 4 | 20,000 | 8100–8119 | 5 | 100 | 2,000,000 |
| Synthetic irregular, scale 4 | 20,000 | 8100–8119 | 5 | 100 | 2,000,000 |
| CoverType stationary extension | 50,000 | 8200–8219 | 5 | 100 | 5,000,000 |
| CoverType abrupt extension | 50,000 | 8200–8219 | 5 | 100 | 5,000,000 |
| **Total** | | | | **600** | **18,000,000** |

Synthetic contexts have 20 dimensions and seven actions. Irregular dwell intervals remain [4000,7000]. The generator's nonlinear coefficient equals nonlinear_scale times .25 in even regimes and 1 in odd regimes. Thus stationary scale 4 has a larger nonlinear term without introducing drift. Scale remains distinct from the family factor; this does not make every regime equally difficult or guarantee neural superiority.

CoverType uses the extension preprocessing contract: a fixed 10% calibration partition excluded from streaming data, preprocessing seed 42, 94 binary features, seven actions. Abrupt labels shift every 10,000 rounds. This tests four changes within 50,000 rounds. It is deliberately separate from the 2.5-million-round historical reference and its 500,000-round changes. Numeric seed pairing applies within a task; shared seed numbers across tasks do not turn task differences into independent replicates. The 20 CoverType replicates randomize stream order/start and learner behavior on one fixed dataset; their intervals characterize that randomization, not uncertainty over a population of independently sampled real datasets.

## Endpoints and analysis

The primary is conditional-NB2 minus UNW cumulative expected pseudo-regret on the default-scale irregular synthetic task. Positive values favor UNW. Report the mean paired benefit, relative benefit with the control mean as denominator, paired whole-seed 95% percentile-bootstrap interval (10,000 resamples; seed 1729), win/tie/loss counts, and exact two-sided sign test excluding ties. The support rule is positive mean, positive interval lower bound and sign p < .05. Sign probability and mean effect are distinct inferential questions.

UNW is compared with each of the four controls on each of the six tasks: 24 comparisons. Excluding the primary leaves 23 secondary tests; their sign-test p-values receive a single Holm correction. All bootstrap intervals remain unadjusted. There is no pooling of task scales, horizons or metric kinds. The CoverType endpoint is cumulative classification mistakes/perfect-label regret, not synthetic pseudo-regret and not regret against the source paper's unavailable classifier predictions.

Descriptive metrics include reward, first/last-quarter regret rates, runtime, peak RSS, prediction MSE to conditional means, extreme output saturation, applied parameter-step norms and sparse expected-regret components. The existing `exploration_cost` field is epsilon times (selector-weighted greedy reward minus uniform reward): the greedy-to-uniform cost, not the oracle-based unavoidable exploration floor. These diagnostics cannot replace the primary endpoint, identify a causal mechanism, or supply calibrated-uncertainty claims. Saved diagnostic rounds are not independent replicates. Runtime includes diagnostics and shared CPU contention.

## Execution and preservation

The run source remains `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653`. The profile used seed 8990 and 5,000 rounds, outside both evaluation namespaces, only to check resources. Original NB2 and UNW each took approximately 1.885 seconds for that CoverType profile with peak RSS around 140 MB. These are short-profile observations, not a guaranteed full-study runtime.

From the project root with the locked Python 3.12 environment:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --frozen python scripts/evaluate_v4.py run --jobs 2
uv run --frozen python scripts/evaluate_v4.py analyze
uv run --frozen python scripts/evaluate_v4_validate.py
```

The startup variables prevent unused numerical-library thread pools from reserving unnecessary process memory. The scientific run already limits numerical work to one thread per worker. The run command resumes the fixed matrix at `runs/extension_v4`. The analyzer refuses incomplete, duplicated, extra or changed runs and writes a new `artifacts/extension_v4_analysis` directory. It validates source/configuration/checkpoint identity, trajectory counters and shared potential outcomes before inference. Existing output directories are not silently replaced. Publication assets include paired CSVs and all six learning-curve panels; shaded bands are plus/minus one sample standard deviation across seeds, not confidence intervals. The independent verifier rechecks the mean/SD tables and all inferential comparisons directly from raw summaries, and binds the completed analysis and raw-input hashes in `artifacts/extension_v4_validation.json`.

No early stopping, outcome-dependent extra seeds, candidate switching or post-outcome retuning is permitted. All planned tasks and controls are reported, including adverse results. The study tests fixed configurations, not each algorithm's best-tuned performance. Modern neural confidence/posterior baselines remain a separate unimplemented comparison and must not be implied by these results.

## Dataset attribution

Jock Blackard (1998), Covertype [Dataset], UCI Machine Learning Repository, DOI [10.24432/C50K5N](https://doi.org/10.24432/C50K5N). The [official dataset page](https://archive.ics.uci.edu/dataset/31/covertype) records 581,012 observations, 54 original features and a CC BY 4.0 license. The 94-feature representation used here is the declared quantile/one-hot preprocessing, not the raw feature count.

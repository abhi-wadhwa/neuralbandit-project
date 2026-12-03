# Independent reference-study QA

Reviewed December 3, 2026. This review is read-only with respect to the frozen scientific source, reference configuration/plan, execution amendment and active experiments. New audit scripts and receipts are separate from those records. No learners were trained for this review.

## Outcome

The source target values, five learned comparator identities, reference settings and deployed NB3 execution mathematics are consistent with the declared interpretation. The completed-study analyzer has a real validation omission: it does not compare checkpoint identity/world metadata with the summary/manifest, enforce matched world hashes across methods, or bind the separate execution provenance. The independent publication gate added here closes those checks without modifying the frozen analyzer.

At the first independent audit, **zero of 100 runs were complete**. Two valid checkpoints represented 3.1 million executed rounds in total. The progress receipt therefore reports `publication_gate_passed: false`. Neither running a full planned matrix nor passing checks on two partial checkpoints establishes completed reproduction.

## Source-paper findings

The inspected source PDF is `artifacts/sources/neuralbandit_1409.8191.pdf`, SHA-256 `a24dba32c9b328aa0c97acc815f4447ac5a2b58d75328a61abe32f7af3ac1413`. Section 5 and the local Figure 1 rendering support:

| Item | Source and interpretation |
|---|---|
| Stationary accuracy | NB2 76%, NB3 73%, LinUCB 72%, CTS 73%, Banditron 57%; these match the frozen analyzer constants |
| Accuracy window | The text explicitly names the last 100,000 predictions in the Banditron clause, then compares the other methods' classification rates in that paragraph. Applying the same window to those rates is a natural contextual interpretation, rather than a separately repeated window specification for every method |
| Repetitions | Ten runs, shuffled repeated CoverType, random stream starting position |
| Representation | 94 binary context features, seven target-class actions |
| Committee | Widths 1, 5, 25, 50, 100 crossed with rates .01, .1, 1; action exploration .005 and model exploration .1 |
| Drift | Circular class relabeling every 500,000 rounds |
| Horizon | Last labeled tick 2.25 million, endpoint one further 250,000 interval: 2.5 million is visually inferred, not explicit prose |
| Comparator metric | Original offline classifier had 93% classification; its per-example predictions are not available here. Perfect-label mistakes and the `0.93*t - reward` proxy must remain separately labeled |

**Additional plotted source baseline:** Figure 1 also contains a Random trace. The frozen study includes all five learned source comparators; it does not simulate an additional random agent. The publication figure can include the analytically known uniform-policy expectation without new learner experiments: expected cumulative mistakes `(1 - 1/7)*t`, or published-accuracy-offset proxy `(.93 - 1/7)*t`. Label this analytic expectation explicitly; no seed-standard-deviation band was measured for it. Do not call the current five-curve output an exact reproduction of every source trace.

The reference's transductive preprocessing, deterministic bin-tie rule, half-squared-error normalization, no-bias network convention, NB3 shared reward attribution, and baseline hyperparameter interpretations remain limitations recorded in the original reproduction contract. A failed numerical reproduction under those interpretations is a reportable result, not permission to retune the frozen benchmark.

## Analyzer checks and concrete gaps

The frozen analyzer correctly refuses incomplete summaries and requires the expected scientific source/configuration hashes. Its final-window metric uses the last 100,000 raw rewards, and percentage-point differences are `100 * (reproduced_accuracy - source_accuracy)`. Its paired differences are NB2 minus the other method: negative cumulative-mistake differences favor NB2, whereas positive accuracy differences favor NB2. Confidence intervals are descriptive paired bootstrap intervals, not a prespecified significance family.

The analyzer also correctly verifies full reward-array length, the exact deterministic-label identity `mistake = 1 - reward`, and checkpoint mistake totals against summary totals. However, those checks alone would not reject a swapped same-length checkpoint if it happened to have matching totals. It does not inspect checkpoint `run_id`, `seed`, `code_hash`, `config_hash` or `data_hash`, nor require equal world hashes across methods within a paired seed. Its `integrity.json` hashes the checkpoint and summary files but omits the execution amendment and per-run accelerated-segment records. A hash of the wrong file is still only a hash; identity checks are necessary as well.

The new independent checker validates those identities, canonical resolved configurations, binary finite rewards, both reward and mistake totals, manifest-defined preprocessing/change schedules, paired world equality, and the prepared dataset checksum. It also binds the original plan/config/source contract/source PDF, all execution-amendment inputs, and every available NB3 segment record. For completed NB3 runs it requires a terminal completed segment reaching the full horizon. Partial checkpoints cannot supply a final-window accuracy or pass publication.

When all 100 runs finish, the checker additionally requires an error-free completed sweep manifest and independently recalculates all per-seed and method means/SDs plus all 16 paired mean/percentile-bootstrap contrasts. It does not import the reference analyzer's calculation helpers. The receipts distinguish complete validation from live progress.

Minor presentation issue: the frozen Markdown results table renders observed accuracy as a percent but the source target as a fraction, and prints unrounded percentage-point differences. The numerical values are correct. Format both accuracies consistently in the paper/publication extractor; no change to frozen numerical outputs is required.

## Execution amendment and equivalence

The amendment binds the NB3-only shim, launcher, tests and actual-checkpoint continuation validation. The deployed path retains the original neural updates and uses the original route for NB2 and other methods. It computes only the sampled action/member scores and batches the same EXP3 probability, sampling and update arithmetic. The frozen configuration uses ordinary EXP3; unsupported selector kinds fall back to the original method.

I found no scientific intervention in that deployed path for the frozen settings. The recorded tests cover selected scores, actions, pending feedback, network/selector states, RNG continuation and checkpoint restore. The two actual continuation comparisons start at 500,000 rounds and run 10,000 additional rounds each. The initial execution switch itself resumed preserved checkpoints at 800,000 and 900,000 rounds; these different round numbers describe different operations, not a mismatch.

As an additional read-only check, I compared the two saved original/optimized continuation pairs using raw array bytes (including dtype/shape and signed zeros) and packed floating scalar bytes, excluding only elapsed time, peak RSS and throughput fields. Both pairs match exactly. See `artifacts/reference_v4_strict_bitwise_review.json`. This strengthens the literal bitwise wording for those recorded pairs; it does not certify all 250 million rounds or every NumPy/CPU platform.

The scientific-source hash alone does not identify the optional runtime shim. Cite the execution amendment as well. Mixed original/accelerated elapsed times are descriptive totals, not a controlled algorithm-efficiency comparison. The original process metadata is historical after switching; current monitoring uses `artifacts/reference_acceleration_process.json` and the acceleration notes.

## Commands and release gate

Deterministic rejection tests, without learner execution:

```powershell
uv run --frozen python scripts/check_reference_v4_tests.py --output artifacts/reference_v4_independent_checker_tests_local.json
```

The initial twelve checks covered changed checkpoint identity, inconsistent checkpoint world hash, mismatched paired worlds, absent accelerated provenance, incomplete terminal execution provenance, premature completed checkpoints, nonfinite rewards, and a valid partial snapshot that yields no final-window outcome. That historical receipt remains `artifacts/reference_v4_independent_checker_tests.json`. The expanded suite now also checks the numerical-thread startup and audited resource/worker transitions; its latest recorded run passed 36 cases in `artifacts/reference_v4_independent_checker_tests_v7.json`. Choose a fresh output name for each rerun; existing receipts are preserved.

For a progress-only audit, use a new output name:

```powershell
uv run --frozen python scripts/check_reference_v4.py --allow-incomplete --output artifacts/reference_v4_independent_progress_next.json
```

After all runs and the automatic final analysis complete:

```powershell
uv run --frozen python scripts/check_reference_v4.py
```

This writes `artifacts/reference_v4_independent_validation.json`. **Require `status == "passed"`, `publication_gate_passed == true`, and `completed_runs == 100` before publishing a completed-reference claim.** The checker refuses to overwrite prior audit receipts. If analysis is not yet present or a check fails, resolve the concrete issue and run a new audit; do not bypass the gate or weaken its expected matrix. The current manuscript's statement that the reference benchmark is incomplete remains appropriate until this gate passes.

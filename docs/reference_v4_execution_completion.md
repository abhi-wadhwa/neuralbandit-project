# Completed reference execution handoff

All 100 frozen reference runs and 250,000,000 rounds completed locally. Original analysis finished at 2026-12-03T12:31:32.712841+00:00. The independent checker, publication extractor, and class-balance extractor all passed by 2026-12-03T12:32:25.146863+00:00. No scientific settings, horizon, seed cohort, source package, or dependency lock changed.

The experiment pool, completion supervisor, resource observer, and streaming exporter have exited. The process JSON is preserved as a historical launch receipt; the completion receipt and final gate establish completion. No mutable live monitor file is an input to the final checker. Bound source, operational helpers, execution receipts, raw files, and generated scientific assets must remain byte-identical.

## Reproduction result

Stationary final-window accuracy retains a substantial neural-method reproduction gap. These differences are descriptive comparisons to the source paper, not a claim that this implementation has identified the cause.

| Method | Source accuracy (%) | Reproduced (%) | Difference (pp) |
|---|---:|---:|---:|
| NB2 | 76.00 | 63.1713 | -12.8287 |
| NB3 | 73.00 | 62.2312 | -10.7688 |
| LinUCB | 72.00 | 72.0628 | +0.0628 |
| CTS | 73.00 | 71.8278 | -1.1722 |
| Banditron | 57.00 | 59.4770 | +2.4770 |

Class balance was analyzed descriptively over the final 100,000 rounds per run: 100 runs, 700 class cells, and zero inferential tests. It is exploratory and outside the frozen inferential families.

| Environment | Method | Micro accuracy (%) | Macro recall (%) |
|---|---|---:|---:|
| covtype_abrupt | banditron | 56.3464 | 31.4274 |
| covtype_abrupt | linear_cts | 64.4837 | 34.1071 |
| covtype_abrupt | linucb | 54.6154 | 30.8310 |
| covtype_abrupt | nb2_original | 56.1027 | 20.5344 |
| covtype_abrupt | nb3 | 51.6503 | 18.6469 |
| covtype_stationary | banditron | 59.4770 | 39.5449 |
| covtype_stationary | linear_cts | 71.8278 | 48.0579 |
| covtype_stationary | linucb | 72.0628 | 49.3339 |
| covtype_stationary | nb2_original | 63.1713 | 29.0841 |
| covtype_stationary | nb3 | 62.2312 | 28.0379 |

## Execution and verification

The five-worker phase advanced 25.1 to 46.9 million checkpointed rounds in 3,379.25 seconds (about 6,451 aggregate rounds/s). After an unrelated allocation spike crossed the 1 GiB commit stop floor, the verified pool was stopped and its checkpoints preserved. Fresh sustained headroom supported the final six-worker BelowNormal pool with validated pre-import numerical-thread settings. The final phase processed 203,100,000 remaining rounds in 6398.01 seconds, including automatic analysis. Its aggregate rate was 31744 rounds/s across different methods. These mixed-method, shared-machine timings are operational observations, not controlled algorithm-efficiency comparisons.

Exact-equivalence tests cover the documented finite checkpoint continuations and algorithm cases. They are not a pairwise bitwise replay of all 250 million rounds. The final independent checker also passed 36 rejection fixtures and verified all 100 run identities, checkpoint totals, paired worlds, analysis outputs, and six recorded execution-environment transitions.

## Delivery artifacts

- `artifacts/reference_v4_independent_validation.json`: full publication gate passed.
- `artifacts/reference_v4_publication/`: source comparison and publication figures.
- `artifacts/reference_v4_class_balance/`: descriptive class results and integrity receipt.
- `artifacts/reference_v4_independent_checker_tests_v7.json`: 36 passing checker fixtures.
- `dist/release-evidence-reference/`: ten method/environment raw-evidence ZIP shards.
- `artifacts/followup_evidence_reference_export.json`: copied verified export receipt.

The BelowNormal streaming export packaged all 100 runs and 250 million rounds; every archived file was reread and checked against its SHA-256 manifest. All ten reference shards are required when reconstructing the complete raw cohort. Total archive size: 395,397,829 bytes. No push was performed by the execution agent.

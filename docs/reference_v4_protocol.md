# Original-paper reproduction: complete reference matrix

The reference study is frozen in `artifacts/reference_v4_plan.json`, with all settings resolved in `configs/reference_v4.yaml`. It executes 100 runs and 250 million rounds: five methods, two CoverType conditions, ten seeds (200–209), and 2.5 million rounds per run. The full horizon is inferred from the source figure; this is disclosed, not presented as a textual source statement.

The five methods are the source's main comparison: NeuralBandit2, NeuralBandit3, Banditron, LinUCB and linear contextual Thompson sampling. The latter two are historical source comparators here, not newly added modern neural baselines. Neural committees have widths 1, 5, 25, 50 and 100, rates .01, .1 and 1, action exploration .005 and model exploration .1. Both stationary streams and circular label shifts every 500,000 rounds use the reference 94-feature encoding. See `reproduction_contract.md` for every implementation interpretation, including the ambiguous NB3 feedback attribution and historical baseline parameter conventions.

No reference run, seed, horizon, comparator or unfavorable outcome is excluded after inspection. The study is not a candidate search. NB3 and NB2 are scheduled first because profiling identifies them as the slowest methods. Ordering does not change scientific settings.

## Outcomes and source comparison

The main source-comparable outcome is accuracy over the last 100,000 predictions. Published stationary values are NB2 76%, NB3 73%, LinUCB 72%, CTS 73% and Banditron 57%. The report shows observed mean and seed SD, absolute percentage-point differences from these rounded source values, and stationary/drift trajectories. Differences are reported as reproduction outcomes and do not trigger retuning.

The available exact cumulative metric is perfect-label mistakes. The original offline classifier's per-example predictions are unavailable. A separate `0.93*t - observed_reward` curve is therefore only a published-accuracy-offset proxy, not an exact reproduction of the source's classifier regret. The analysis retains that distinction in names and documentation. Inference is descriptive paired whole-seed percentile bootstrap intervals (10,000 resamples, fixed analysis seed 2026); no confirmatory significance family is claimed.

All five historical comparators, the full horizon, and all seeds must complete before the full source comparison is called complete. Completing the experiment does not guarantee reproducing the published ranking or percentages. A scientifically useful failed reproduction is reported explicitly.

## Measured compute and status

A separate 20,000-round profile used seed 9200, not a reference-evaluation seed. Measured runner elapsed seconds were NB2 6.02, NB3 11.49, Banditron .59, LinUCB 1.53 and CTS 1.42. Loading/encoding added approximately 1–3 seconds per run. These measurements were taken on an AMD Ryzen 7 8700F (8 physical cores, 16 logical), with one numerical thread per worker. Steady runner RSS in those profiles was approximately 130–134 MiB; startup transient memory and longer checkpoint arrays add to that.

Linear extrapolation suggests approximately 14.6 serial CPU-hours for the entire matrix, before contention and larger checkpoint I/O. Two workers have a 7.3-hour ideal lower estimate; four workers would have 3.7 hours. These are estimates, not promised finish times. The initial launch uses two workers because the shared machine has limited free physical memory. The orchestration does not shorten the study to fit a time estimate.

Live launcher metadata is in `artifacts/reference_v4_process.json`. Progress is recorded in `runs/reference_v4/`, `artifacts/reference_v4_run.stdout.log` and `artifacts/reference_v4_run.stderr.log`. A running sweep is not a completed result. Final status is established by a completed sweep manifest plus successful full-matrix analysis.

## Run and resume

From the project root, with the locked Python 3.12 environment and prepared CoverType cache:

```powershell
uv run --frozen python scripts/reference_v4_study.py run --jobs 2
```

The command resumes valid existing checkpoints and refuses changed scientific source/configuration. Do not run a second launcher against the same output while the first one is active. The existing scientific source, dependencies, earlier frozen plans and prior results must remain unchanged during the sweep.

On successful completion, the launcher invokes the full-matrix analyzer. To analyze separately, after checking the sweep has finished:

```powershell
uv run --frozen python scripts/reference_v4_study.py analyze --analysis-output artifacts/reference_v4_analysis
```

The analyzer refuses incomplete runs, mismatched identities, and existing analysis output. It checks checkpoint rewards and mistakes against summaries, records hashes, and writes per-seed outcomes, means/SDs, paired contrasts, learning curves, and a source-comparison report. Raw checkpoints remain local under ignored `runs/`; compact final evidence can be included in the release.

The analyzer's deterministic-fixture smoke test is separate from research evidence and writes only under `runs/reference_v4_analyzer_smoke`. Its validation receipt is `artifacts/reference_v4_analyzer_validation.json`. This tests known metric values and rejection of incomplete or changed cohorts without training new models.

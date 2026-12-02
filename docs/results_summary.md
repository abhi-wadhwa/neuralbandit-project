# Recorded validation and pilot results

This page preserves the initial build's evidence and source revision. For the later critical review, 580-run studies, and independent confirmation, see [methodology_v2_results.md](methodology_v2_results.md).

Date: December 2, 2026. These are executed results, not expected outcomes. The implementation is ready for further experiments; the proposed improvement is not established.

## Build validation

- 98 tests passed, including the optional independent PyTorch gradient oracle. Ruff lint and formatting checks passed.
- Independent checks cover neural gradients, selector updates, chosen-action feedback isolation, deterministic worlds, checkpoint replay, strict configurations, frozen tuning selection, and report integrity.
- 109 completed runs under `runs/final`, totaling 885,000 online rounds, all using code hash `94f76f169d6dcf16d4693c3b66c5973d26dedaab0c1d954513d03a3ffe8c9723`.
- Source wheel built successfully; every source module was checked against the wheel and Git inventory. A separate 100-round execution from the extracted wheel passed outside the source checkout. Installed wheels hash their package bytes and installed distribution versions; source checkouts hash source files and the dependency lock. Python 3.12 and exact source-install dependencies are captured by `uv.lock`.

| Executed suite | Runs | Total rounds | Purpose |
|---|---:|---:|---|
| Synthetic pilot | 12 | 240,000 | Full 15-model committee; four selector mechanisms |
| CoverType pilot | 6 | 30,000 | Real-data ingestion, preprocessing, original/discounted/LinUCB |
| Pipeline tuning | 18 | 90,000 | Three candidates, two environments, three tuning seeds |
| Pipeline evaluation | 48 | 480,000 | Frozen choice, four families, three held-out seeds |
| Baseline profile | 5 | 5,000 | CoverType throughput for remaining baselines |
| Integration | 20 | 40,000 | All ten agent/selector variants on small synthetic streams |
| **Total** | **109** | **885,000** | |

The standalone smoke runs and the earlier `runs/validated` suite use older source versions and are excluded from these counts. The final release rerun follows a packaging/provenance fix; learning algorithms were unchanged. Integration and profiling runs check execution; they are not research comparisons.

## What the pilots show

The first synthetic abrupt-drift pilot used 20,000 rounds and three seeds. Discounted NB2 earned 328.33 more rewards than original NB2 on average, but its paired 95% bootstrap interval was [-95, 815]. Against uniform committee selection the difference was only +3.67, with interval [-1128, 968]. This does not establish an advantage. The reset period of 5,000 rounds coincides with this pilot's change interval and favors that comparator.

The CoverType pilot used 5,000 rounds and two seeds. Mean reward rates were 47.41% for discounted NB2, 43.03% for original NB2, and 56.15% for LinUCB. Two seeds and a short horizon are insufficient for an improvement claim. CoverType regret is measured against the perfect-label oracle; it is not the original paper's offline-classifier regret.

The separate tuning demonstration selected a **250-round half-life**. Mean tuning reward was 0.482667, compared with 0.480867 for a 1,000-round half-life and 0.476333 for no forgetting. Tuning seeds were 10–12; held-out seeds were 100–102. Frozen selection was applied only to the discounted variant, with selection and source hashes verified.

| Held-out family | Discounted minus original rewards per 10,000 rounds | Paired 95% bootstrap interval |
|---|---:|---|
| Abrupt | -157.00 | [-383, 21] |
| Gradual | -158.33 | [-408, -31] |
| Irregular | -145.33 | [-360, -11] |
| Stationary | -235.33 | [-355, -84] |

The tuned discounted selector underperformed original NB2 in every held-out pilot family. Three seeds give weak uncertainty estimates; these exploratory comparisons are not multiplicity-adjusted confirmatory findings. Do not use this table to claim that discounting universally fails, or select only the favorable initial pilot as evidence that it succeeds.

## Inspect the evidence

- [Initial pilot report](../runs/final/pilot_report/results.md): 18 runs, reward/regret curves, paired comparisons, adaptation diagnostics.
- [Held-out pipeline report](../runs/final/pipeline_report/results.md): 48 runs across four environments.
- [Frozen pilot selection](../runs/final/pipeline_selection.json).
- Each suite retains its sweep manifest; each run retains resolved configuration, summary, checkpoint, metrics, and diagnostics.

Both reports passed strict integrity verification. An independent agent recomputed pilot counters and change windows from checkpoints, checked the tuning scores and disjoint seed sets, and visually reviewed figures. Diagnostic network scores are sparse single-context snapshots, not estimates of average expert quality. Plot bands show one sample standard deviation, not confidence intervals.

These links refer to local generated artifacts, which are excluded from Git. Report integrity records point to the original run locations. On another machine, regenerate reports from its runs instead of treating copied absolute paths as portable evidence.

```powershell
uv run --frozen neuralbandit verify --report runs/final/pilot_report
uv run --frozen neuralbandit verify --report runs/final/pipeline_report
```

## Remaining research work

The full 944-run matrix (398.4 million rounds), historical long-horizon replication, main ablations, and final ACM manuscript have not been completed. The short pipeline selection is not a substitute for the full tuning plan. The reproducibility contract documents unresolved source-paper conventions; no exact-reproduction or novelty claim is made.

Run the declared full plan before drawing a main conclusion. If the negative result persists, investigate whether selector forgetting can help when the neural experts themselves adapt slowly, and whether the environment causes meaningful changes in expert ranking. A changed method or environment requires a new versioned experiment plan and fresh evaluation seeds; do not optimize on these held-out pilot results and continue calling them unseen data.

# NeuralBandit: Variance Reduction under Drift

A CPU-first research implementation of neural contextual-bandit committees, with audited reproduction choices, selector forgetting, and lower-variance feedback estimators. Independent studies distinguish the original forgetting hypothesis from the later variance-reduction extension.

**Status (December 2, 2026):** critical methodology review completed with **129 passing tests and 580 research runs (11.6 million online rounds)**. The original forgetting proposal did not establish an improvement. New marginal-weighting/shared-feedback options were tested separately, then under matched exploration/rate controls and an independent 20-seed cohort. The combined method reduced regret by 8.97% on irregular drift and 14.10% on stationary streams versus matched NB2; marginal weighting alone also improved. Shared feedback's incremental value remains uncertain, and LinUCB remains stronger and faster.

Start with the [critical review](docs/methodology_review.md), [executed results](docs/methodology_v2_results.md), and [methodology runbook](docs/methodology_runbook.md). The full historical reproduction, long-horizon main evaluation, and manuscript remain outstanding. Earlier [build/pilot results](docs/results_summary.md) and [compute profile](docs/compute_profile.md) are preserved as historical evidence.

## Start here

Requires **Python 3.12** and [uv](https://docs.astral.sh/uv/). Run from this repository's root. Initial dependency installation requires network access; the synthetic smoke experiment itself is offline.

```powershell
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen neuralbandit run --config configs/smoke.yaml --output runs/my_smoke
uv run --frozen neuralbandit report --evaluation runs/my_smoke --output artifacts/my_smoke_report
uv run --frozen neuralbandit verify --report artifacts/my_smoke_report
```

Open `artifacts/my_smoke_report/results.md`. It links to figures and CSV tables. Use fresh output names; completed runs and generated reports are not silently overwritten.

For the independent PyTorch gradient check, install the optional CPU oracle:

```powershell
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
```

PyTorch is used as a validation oracle. The online neural updates use vectorized NumPy float64 backpropagation to avoid tiny-network framework overhead. Network weights remain independent, and future online rounds are not batched together. See [algorithm notes](docs/algorithm_notes.md) for the equivalence tests and numerical conventions.

Use [QUICKSTART.md](docs/QUICKSTART.md) for pip installation, the tuning-to-evaluation workflow, checkpoints, reports, and troubleshooting.

For an orchestrated run that handles tuning, freezing, evaluation, reports, and verification:

```powershell
uv run --frozen python scripts/run_study.py --stage pipeline --jobs 2 --output runs/my_pipeline
```

Available stages are `smoke`, `pilot`, `pipeline`, and `full`. Repeating the same command resumes completed work. `full` schedules 944 runs and 398.4 million rounds; inspect the compute profile first. The completed local pilot reports are under `runs/final/pilot_report` and `runs/final/pipeline_report`.

## What is implemented

- NeuralBandit1/2, discounted EXP3, periodic selector reset, and uniform model selection.
- Opt-in exact marginal-action neural weighting and EXP4-style shared selector feedback, with independent factorial and matched-control evaluations.
- NeuralBandit3 under a documented interpretation of the source's terse feedback attribution.
- LinUCB, discounted LinUCB with a fixed tunable confidence multiplier, linear Thompson sampling, and Banditron.
- Indexed synthetic stationary/abrupt/gradual/irregular streams with matched potential rewards across agents.
- CoverType acquisition, checksummed caching, 94-feature encoding, and separate reference/extension preprocessing protocols.
- Sequential runner, independent RNG streams, immutable run identities, checkpoints, sweep manifests, and frozen tuning selections.
- Paired-seed bootstrap analysis, explicit regret definitions, adaptation diagnostics, and artifact-integrity verification.

The implementation choices are recorded in [reproduction_contract.md](docs/reproduction_contract.md), [deviations.md](docs/deviations.md), and [algorithm_notes.md](docs/algorithm_notes.md). In particular, no biases, half-squared-error scaling, conditional action propensity, and the NB3 credit rule must be disclosed in the paper. D-LinUCB and CTS use practical exploration settings rather than reproducing every theoretical parameter schedule. A modern neural baseline such as NeuralUCB is not currently part of the implementation.

## Experiment stages

| Config | Purpose |
|---|---|
| `smoke.yaml` | Offline end-to-end check: small committee, two seeds |
| `integration.yaml` | Exercise all implemented agents on a small synthetic stream |
| `pilot.yaml` | Full committee, original/discounted/reset/uniform, short abrupt drift |
| `covtype_pilot.yaml` | Check the real-data pipeline on a short stream |
| `pipeline_tune.yaml`, `pipeline_evaluation.yaml` | Short demonstration of tuning, freezing, and applying a selection; not final evidence |
| `tune.yaml` | Main hyperparameter selection on declared tuning seeds |
| `evaluation.yaml` | Held-out evaluation across synthetic families and CoverType |
| `ablations.yaml` | Half-life and committee-size sensitivity |
| `reference.yaml` | Historical comparison: 100 runs at 2.5 million rounds each |
| `methodology_v2.yaml` | Fixed mechanism comparison: 240 runs, 4.8 million rounds |
| `sensitivity_v2.yaml` | Exploratory exploration/rate controls: 180 runs, 3.6 million rounds |
| `confirmation_v2.yaml` | Locked independent short confirmation: 160 runs, 3.2 million rounds |

The full reference matrix is **250 million online rounds**. Profile the actual machine and inspect `preflight` output before scheduling it; no fixed runtime is promised. Reference and extension metrics/protocols must remain distinct.

```powershell
uv run --frozen neuralbandit data prepare --dataset covtype --output data/covtype
uv run --frozen neuralbandit run --config configs/pilot.yaml --jobs 2 --output runs/my_pilot
uv run --frozen neuralbandit preflight --config configs/reference.yaml --profile runs/my_pilot --jobs 2
```

## Research safeguards

The learner receives only context and the chosen action's reward. Hidden labels, unchosen rewards, change schedules, and diagnostic expert scores are evaluator-only. Reports use whole paired seeds as statistical replicates, label the regret comparator, and reject incomplete planned matrices by default.

Do not edit source code, `pyproject.toml`, or `uv.lock` during a sweep. Source hashes identify executed code, and frozen tuning selections are rejected after source/dependency changes. Retune after scientific changes. Keep tuning and held-out evaluation seeds separate.

The main evaluation requires a frozen selection from the full `tune.yaml` plan. It must contain every requested `selection_key`; the short pipeline selection only covers the discounted selector and is insufficient for the main study. Explicit ablation variants keep their declared settings unless they request a selection key.

`--allow-incomplete` is available for explicitly labeled exploratory reports. It does not turn missing runs into completed evidence or excuse corrupt numerical artifacts. Report output directories must be new. `verify` checks source/artifact hashes; it does not certify novelty or publication readiness.

## Repository map

```text
src/neuralbandit/agents/       Algorithms and selectors
src/neuralbandit/environments/ Synthetic and CoverType streams
src/neuralbandit/data/         Data acquisition and preprocessing
src/neuralbandit/analysis/     Validation, paired statistics, plots, reports
src/neuralbandit/runner.py     Sequential execution and checkpoints
configs/                      Resolved experiment plans and sweeps
tests/                        Scientific-correctness and integration tests
docs/                         Protocol, fidelity decisions, usage, results
paper/outline.md              Evidence-dependent paper structure
runs/                         Local run artifacts (not source code)
artifacts/                    Generated reports, source audit, figures
```

The original project brief is [ARCHITECTURE.md](ARCHITECTURE.md). The analysis plan is [experiment_protocol.md](docs/experiment_protocol.md).

## Research sources

- [Allesiardo, Féraud, and Bouneffouf: A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191).
- [Besbes, Gur, and Zeevi: Stochastic Multi-Armed-Bandit Problem with Non-stationary Rewards](https://proceedings.neurips.cc/paper_files/paper/2014/file/91ba7292e5388b90b58d0b839a7f19ec-Paper.pdf).
- [Russac, Vernade, and Cappé: Weighted Linear Bandits for Non-Stationary Environments](https://arxiv.org/abs/1909.09146).

This project evaluates selection-layer forgetting in a neural committee. Forgetting itself is established prior work, and any improvement claim must come from recorded experiments.

# NeuralBandit: Reward Learning and Selection

A CPU-first research implementation of neural contextual-bandit committees, with audited reproduction choices, selector forgetting, feedback estimators, and controlled reward-fitting experiments. Independent studies separate the original forgetting hypothesis, variance-reduction extensions, and the later learning investigation.

**Status (December 2, 2026): 160 tests pass.** The v3 investigation completed **360 new research runs / 7.2 million online rounds**, plus matched-feedback and fitting diagnostics. On an independent 20-seed confirmation, unweighted MSE reduced regret by **17.04% on irregular drift and 27.58% on stationary streams** versus the prior marginal-weighted neural method, winning all paired seeds. It also beat the normalized-IPS scale control. LinUCB remained stronger and faster. Unweighted training changes the regression target; this is not a new regret guarantee or a general superiority claim.

Start with the [v3 findings and held-out results](docs/v3_results.md), [claims review](docs/v3_claims_review.md), [artifact guide](docs/v3_artifact_guide.md), and [runbook](docs/methodology_runbook.md). The [earlier v2 study](docs/methodology_v2_results.md) retains its 580 runs / 11.6 million rounds, including the inconclusive forgetting/shared-feedback increments. Together these reviews contain 940 research runs / 18.8 million online rounds, excluding earlier pilots and offline diagnostics. The full historical reproduction, long-horizon main evaluation, real-data extension validation, and manuscript remain outstanding.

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
- Opt-in normalized IPS, unweighted regression, scaled BCE, matched zero-initialized hidden biases, and actual parameter-step diagnostics; defaults remain unchanged.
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
| `development_v3.yaml` | Fixed eight-cell learning factorial plus two controls: 200 runs, 4 million rounds |
| `confirmation_v3.yaml` | Frozen unweighted-MSE confirmation with three controls: 160 runs, 3.2 million rounds |
| `candidate_v3.yaml` | One-run unweighted-MSE preset using development/demo seed 5020 |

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

Forgetting, importance weighting, and unweighted reward regression are established ideas. The project's contribution must be described through its controlled evidence and explicit limitations, not an unsupported claim to have invented these mechanisms.

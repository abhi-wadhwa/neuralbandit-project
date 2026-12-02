# Running and assigning the methodology studies

Read [methodology_review.md](methodology_review.md) and [methodology_v2_results.md](methodology_v2_results.md) before interpreting a run. The plans distinguish retrospective review, a fixed mechanism study, exploratory sensitivity, and a locked short-horizon confirmation. Do not pool these cohorts and call the result held out.

The newer learning investigation is described in [v3_results.md](v3_results.md), with diagnostic provenance in [v3_artifact_guide.md](v3_artifact_guide.md). Its scientific source hash differs from v2. To reproduce the historical v2 source exactly, use an isolated checkout of commit `2321d315c3b0b775437739bf633010e597d2c099`; current default trajectories are regression-tested for equivalence, but source hashes must remain distinct.

## Run the v3 learning study

The recorded configs fix 200 development runs and 160 confirmation runs, totaling 7.2 million online rounds. The confirmation candidate was selected before its seed cohort was accessed. These commands reproduce the recorded settings in new directories; designing a new candidate requires a new development/confirmation split.

```powershell
uv run --frozen neuralbandit sweep --config configs/development_v3.yaml --jobs 2 --output runs/reproduced_development_v3 --resume
uv run --frozen neuralbandit sweep --config configs/confirmation_v3.yaml --jobs 3 --output runs/reproduced_confirmation_v3 --resume
uv run --frozen neuralbandit run --config configs/candidate_v3.yaml --output runs/my_v3_candidate
```

The candidate preset runs unweighted MSE with the existing 15-model bank and selected-model EXP3, action exploration .05, and rates [.001,.01,.1]. Its seed 5020 is a development/demo seed; no run with that preset was used to select the method. It changes the supervised risk weighting and does not provide a new regret guarantee. The [analysis protocol](v3_analysis_protocol.md) gives the frozen analyzer commands. To reanalyze the recorded local evidence, use fresh analysis output paths; to analyze regenerated runs, generate a corresponding development selection so its provenance points to those runs.

## Reproduce the software checks

Run from the project root with Python 3.12:

```powershell
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
uv run --frozen ruff check src tests scripts
```

The optional PyTorch oracle independently checks gradients. NumPy performs the online experiments. Keep `src`, `pyproject.toml`, and `uv.lock` fixed during a sweep. Logs bind results to a source hash; edited scientific code requires a new study/version rather than silently resuming old runs.

## Run the three cohorts

The following use new output paths. Two workers are a conservative default; the recorded local studies used three after profiling available memory. The complete matrix is 580 runs / 11.6 million rounds, excluding smoke and earlier pilot runs.

```powershell
uv run --frozen neuralbandit sweep --config configs/methodology_v2.yaml --jobs 2 --output runs/reproduced_mechanism --resume
uv run --frozen python scripts/analyze_methodology_study.py --input runs/reproduced_mechanism --output artifacts/reproduced_mechanism

uv run --frozen neuralbandit sweep --config configs/sensitivity_v2.yaml --jobs 2 --output runs/reproduced_sensitivity --resume
uv run --frozen python scripts/analyze_sensitivity.py --input runs/reproduced_sensitivity --output artifacts/reproduced_sensitivity

uv run --frozen neuralbandit sweep --config configs/confirmation_v2.yaml --jobs 2 --output runs/reproduced_confirmation --resume
uv run --frozen python scripts/analyze_methodology_study.py --input runs/reproduced_confirmation --output artifacts/reproduced_confirmation
```

Use a fresh analysis output directory; analyzers do not overwrite an existing report. They validate complete matrices, paired environments/seeds, hashes, comparator identities, and diagnostic calculations. Generated reports contain source hashes and an `integrity.json`; paths refer to the local run locations. On a different machine, regenerate reports from that machine's runs.

The existing completed run roots are `runs/methodology_v2`, `runs/sensitivity_v2`, and `runs/confirmation_v2`. The original `runs/final` suite is historical evidence from the previous source revision; do not silently merge source versions. The `full` orchestration command in the main README still refers to the earlier long-horizon replication/forgetting matrix, not these three studies.

## Use a reviewed candidate

Two single-method presets retain the confirmed exploration .05 and rates [.001,.01,.1]: `configs/candidate_marginal.yaml` is the simpler lower-cost candidate, and `configs/candidate_combined.yaml` adds shared selector feedback. Both use development seed 2020, not reserved future main-evaluation seeds. They are valid configurations; no new experiment was launched with these demo presets after the final stopping rule.

```powershell
uv run --frozen neuralbandit run --config configs/candidate_marginal.yaml --output runs/my_candidate
```

These candidates improved upon matched NB2 on the declared short synthetic protocols. They are not proven best algorithms, and LinUCB was stronger/faster. Changing the setting or method requires new evidence rather than extending the scope of the recorded result.

## Assigned review responsibilities

| Workstream | Delivered evidence | Acceptance requirement |
|---|---|---|
| Algorithm correctness | `docs/review_algorithm.md`, estimator tests, NumPy/PyTorch oracle | Same default algorithm, explicit opt-in changes, no unobserved feedback, fixed-state estimator claims separated from regret claims |
| Environment and design | `docs/review_environment.md`, `artifacts/methodology_environment` | Difficulty changes, realizability, majority-class context, seed exposure, and benchmark limits disclosed |
| Metrics and inference | `docs/review_metrics.md`, analysis scripts and CSV/JSON/figures | Whole-seed pairing, explicit multiplicity family, no event pseudo-replication, no selected-setting confirmation on its tuning cohort |
| Expert comparator audit | `scripts/analyze_expert_coverage.py`, `artifacts/methodology_expert_coverage` | Context-dependent oracle separated from fixed-expert comparison; evolving-bank diagnostics not presented as counterfactual training results |
| Integration and experiments | Frozen plans, source hashes, sweep manifests, tests, result synthesis | Complete declared grids, checkpoint replay, no optional seed extension, full reporting of adverse results |

Future main evaluation and ablation seeds are 4000–4009. The consumed confirmation seeds 3000–3019 are no longer an unused pool. Any new method, new parameter selection, or outcome-driven benchmark change needs its own development/confirmation separation.

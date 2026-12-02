# Running the research project

All commands below are run from the repository root in PowerShell. Use unique output names for a new experiment version. The examples invoke implemented CLI commands, but they do not imply the long experiments have already completed.

## 1. Install Python and dependencies

Use Python **3.12**; the package deliberately excludes other Python minor versions to keep the environment consistent. With `uv` installed:

```powershell
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen ruff check src tests
```

For the optional independent PyTorch autograd oracle:

```powershell
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
```

Keep `--extra oracle` on subsequent `uv run` commands when you want that optional dependency retained. Training does not require PyTorch or a GPU.

Alternative without uv, using the Windows Python launcher:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e . pytest ruff
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m neuralbandit.cli --help
```

If the launcher is unavailable, substitute the full path to your Python 3.12 executable. Pip resolves the permitted dependency ranges rather than reproducing `uv.lock`; record its installed versions if using that route for experiments. To add the optional CPU oracle with pip, install the CPU torch wheel from its official index, then install this package's oracle extra:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[oracle]"
.\.venv\Scripts\python.exe -m pytest -q
```

For all commands below, the pip equivalent replaces `uv run --frozen neuralbandit` with `.\.venv\Scripts\python.exe -m neuralbandit.cli`.

## 2. Offline smoke and integration checks

```powershell
uv run --frozen neuralbandit run --config configs/smoke.yaml --output runs/my_smoke
uv run --frozen neuralbandit run --config configs/integration.yaml --jobs 2 --output runs/my_integration
uv run --frozen neuralbandit report --evaluation runs/my_smoke --output artifacts/my_smoke_report
uv run --frozen neuralbandit verify --report artifacts/my_smoke_report
```

These synthetic runs need no dataset download after dependencies are installed. The smoke configuration has two small configurations and two seeds. The integration configuration exercises the implemented baseline APIs. Neither is a research-quality performance comparison.

The report contains `results.md`, `per_seed.csv`, `aggregates.csv`, `comparisons.csv`, figures, `report.json`, and `integrity.json`. A single-seed paired comparison has a point estimate but no uncertainty interval. Curve shading is sample standard deviation across seeds, not a confidence interval.

## 3. Download CoverType and measure the pilot

```powershell
uv run --frozen neuralbandit data prepare --dataset covtype --output data/covtype
uv run --frozen neuralbandit run --config configs/covtype_pilot.yaml --jobs 2 --output runs/my_covtype_pilot
uv run --frozen neuralbandit run --config configs/pilot.yaml --jobs 2 --output runs/my_pilot
uv run --frozen neuralbandit preflight --config configs/reference.yaml --profile runs/my_pilot --jobs 2
```

The first data command needs network access and caches verified data. Subsequent runs use the cache. `preflight` expands the run count and estimates compute from measured throughput. An unprofiled algorithm uses a fallback estimate; this is not a reliable benchmark for a more expensive method. Choose worker count based on the reported memory/CPU recommendation and actual machine load.

The historical reference config contains 100 runs, each 2.5 million rounds. Its 250-million-round workload is separate from the shorter extension evaluation. The source figure horizon is an audited interpretation, described in the reproduction contract.

## 4. Demonstrate tuning and freezing on short streams

```powershell
uv run --frozen neuralbandit tune --config configs/pipeline_tune.yaml --jobs 2 --output runs/my_pipeline_tune
uv run --frozen neuralbandit freeze --input runs/my_pipeline_tune --output artifacts/my_pipeline_selection.json
uv run --frozen neuralbandit sweep --config configs/pipeline_evaluation.yaml --selection artifacts/my_pipeline_selection.json --jobs 2 --output runs/my_pipeline_evaluation
uv run --frozen neuralbandit report --evaluation runs/my_pipeline_evaluation --output artifacts/my_pipeline_report
```

This proves the workflow, not the hypothesis. The short pipeline tune covers only a small candidate/environment set. Its selection must not be presented as the completed main tuning protocol or used to avoid the full comparison described below.

Only the discounted selector requests a frozen selection in this demonstration. The main evaluation requests additional tuning groups, so its selection must come from the full `tune.yaml` plan.

## 5. Run the planned main study

Finish correctness checks, inspect pilot stability, and freeze the source version before this stage. Do not edit source code or the dependency files during execution.

```powershell
uv run --frozen neuralbandit tune --config configs/tune.yaml --jobs 2 --output runs/my_tuning
uv run --frozen neuralbandit freeze --input runs/my_tuning --output artifacts/my_selection.json
uv run --frozen neuralbandit preflight --config configs/evaluation.yaml --selection artifacts/my_selection.json --profile runs/my_pilot --jobs 2
uv run --frozen neuralbandit sweep --config configs/evaluation.yaml --selection artifacts/my_selection.json --jobs 2 --output runs/my_evaluation
uv run --frozen neuralbandit sweep --config configs/ablations.yaml --selection artifacts/my_selection.json --jobs 2 --output runs/my_ablations
uv run --frozen neuralbandit sweep --config configs/reference.yaml --jobs 2 --output runs/my_reference
```

Freezing verifies the declared tuning coverage and selects one winner per tuning group. Selection files cannot be overwritten. Applying a selection requires its source hash to match and held-out evaluation seeds not to overlap tuning seeds. Any scientific code/dependency change requires a fresh tuning version.

Every variant with a `selection_key` must find that key in the frozen file; full evaluation refuses missing selections. Variants without a key keep their declared settings, including explicit sensitivity ablations. Applied variants record `selection_applied` and `selection_hash` in their resolved configs.

Generate separate reports so each experiment's evidence remains easy to inspect:

```powershell
uv run --frozen neuralbandit report --evaluation runs/my_evaluation --output artifacts/my_evaluation_report
uv run --frozen neuralbandit report --ablations runs/my_ablations --output artifacts/my_ablation_report
uv run --frozen neuralbandit report --reference runs/my_reference --output artifacts/my_reference_report
uv run --frozen neuralbandit verify --report artifacts/my_evaluation_report
```

Alternatively, pass `--evaluation runs/my_evaluation --ablations runs/my_ablations --reference runs/my_reference` to one report command with a fresh output folder. The report keeps experiment, track, and environment groups separate; shared method/seed pairs across distinct suites are not pooled into extra replicates.

Reports fail on missing declared runs, duplicate replicates, mismatched paired datasets, incompatible regret/horizon/code definitions, or nonfinite artifacts. `--allow-incomplete` permits explicitly disclosed missing/failed runs for exploration; it does not bypass scientific data validation. Never treat an incomplete report as the final experiment matrix.

## 6. Checkpoints and safe reruns

Use the same command, config, code, data, and output root with `--resume` to continue an interrupted sweep or reuse verified completed runs. A fresh output directory starts a new sweep.

```powershell
uv run --frozen neuralbandit sweep --config configs/evaluation.yaml --selection artifacts/my_selection.json --jobs 2 --output runs/my_evaluation --resume
```

For a deliberate short checkpoint test, `--stop-after 300` stops each run after 300 additional rounds and records it as paused. Resume without that flag to complete it. The CLI does not turn a paused run into completed evidence.

Only load this project's trusted locally generated checkpoint files; they contain Python-serialized state. Code or data changes invalidate resume compatibility. Keep old runs rather than relabeling them as a new version.

## 7. Interpret outputs

Each run directory includes the resolved config, environment and source manifest, exact cumulative counters, sampled diagnostics, and a checkpoint. The sweep manifest lists expected runs. Report verification checks both generated artifact checksums and original input-file checksums, so keep the input runs alongside the report.

Synthetic pseudo-regret uses expected rewards known to the evaluator. CoverType perfect-label regret is a mistake count. Neither is the original paper's offline-classifier regret comparator. Read the regret label on every table and figure.

Selector probabilities and greedy expert scores diagnose the current committee along that learner's trajectory. They do not show what each expert would have learned alone. Positive paired mean differences with wide intervals, or tiny pilot studies, are not proof of a general improvement.

## 8. Common errors

| Message | Action |
|---|---|
| Output/sweep/report already exists | Use a fresh output version; use `--resume` only for a compatible run sweep |
| Code differs from frozen tuning version | Restore the exact version or retune; do not edit the stored hash |
| Missing CoverType cache | Run `data prepare` and use the configured data directory |
| Incomplete required run matrix | Inspect failed/paused run summaries, resolve the cause, and resume |
| Mixed code/data/horizon or duplicate replicate | Separate incompatible experiment versions; do not pool them |
| Nonfinite update or metric | Preserve the failure, inspect source/config, and document any algorithmic stabilization |
| Report checksum mismatch | Source or generated artifacts changed; investigate and regenerate into a new report directory |

See [ARCHITECTURE.md](../ARCHITECTURE.md) for implementation rationale and [experiment_protocol.md](experiment_protocol.md) for the declared scientific analysis.

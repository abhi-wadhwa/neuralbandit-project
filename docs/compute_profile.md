# Compute profile and execution

The project was exercised locally on Windows with Python 3.12, 16 logical processors, and roughly 16 GiB RAM. Runs use CPU float64 and one BLAS thread per worker. Two concurrent workers completed the pilot and tuning/evaluation workflows successfully.

## Measured throughput

These rates come from completed run summaries. Short runs, context dimensions, diagnostics, initialization, and contention affect timings; rates do not guarantee long-run performance.

| Method / workload | Approximate rounds/second |
|---|---:|
| Original NB2, full committee, synthetic pilot | 4,164 |
| Discounted NB2, full committee, synthetic pilot | 4,122 |
| Original NB2, full committee, CoverType pilot | 2,825 |
| Discounted NB2, full committee, CoverType pilot | 3,036 |
| NB3, full committee, CoverType 1,000-round profile | 1,792 |
| LinUCB, CoverType 1,000-round profile | 9,520 |
| Discounted LinUCB, CoverType 1,000-round profile | 1,125 |
| Linear CTS, CoverType 1,000-round profile | 10,103 |
| Banditron, CoverType 1,000-round profile | 21,640 |

The last five profiles used about 131–133 MiB process peak RSS, excluding other processes and system cache. Main runs can have larger pre-generated environments. Available RAM fluctuates, so check before increasing workers.

## Full study budget

| Stage | Runs | Online rounds |
|---|---:|---:|
| Tuning | 204 | 20,400,000 |
| Held-out evaluation | 480 | 96,000,000 |
| Ablations | 160 | 32,000,000 |
| Historical reference | 100 | 250,000,000 |
| **Total** | **844** | **398,400,000** |

[Preflight output](../artifacts/compute_preflight.json) records estimates from completed local profiles. Its current ideal two-worker total is about 8.9 hours, but it pools throughput by algorithm across dimensions and committee sizes. In particular, small integration profiles can make these estimates optimistic. Budget an extended run, inspect progress and disk usage, and treat the estimate as planning information rather than a completion promise. The nominal checkpoint estimate is about 10.5 GiB plus datasets and report artifacts.

## Commands

Run from the project root. To reproduce the short tune/freeze/evaluate workflow:

```powershell
uv sync --frozen
uv run --frozen python scripts/run_study.py --stage pipeline --jobs 2 --output runs/my_pipeline
```

To execute the complete declared research matrix:

```powershell
uv run --frozen neuralbandit preflight --config configs/evaluation.yaml --profile runs/validated --jobs 2
uv run --frozen python scripts/run_study.py --stage full --jobs 2 --output runs/full_study
```

The orchestrator executes subprocesses with checked exit codes, limits BLAS threads, resumes completed runs, freezes tuning selections, and verifies final reports. Repeat the same command to resume after interruption. The last unfinished checkpoint interval may be replayed. Leave source files, `pyproject.toml`, and `uv.lock` unchanged during a study; source mutations invalidate resume or frozen-selection compatibility.

Current completed evidence is under `runs/validated`. No full study is running in the background as part of this delivery. The short stage verifies the machinery; it does not satisfy the main experimental plan.

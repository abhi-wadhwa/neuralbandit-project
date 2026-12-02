# Version-3 evidence and reproduction map

The authoritative scientific code is copied byte for byte in `artifacts/v3_source_snapshot`, including `pyproject.toml` and `uv.lock`. The development freeze records every file hash and the combined runner source identity. Run from the project root with the locked Python 3.12 environment. Use new output directories when reproducing; diagnostic scripts and analyzers refuse to overwrite recorded evidence.

| Evidence | Script | Recorded artifacts | Scope |
|---|---|---|---|
| Retrospective learning audit | `scripts/v3_audit_existing.py` | `artifacts/v3_existing` | Existing v2 confirmation; descriptive hypotheses |
| Oracle capacity diagnostic | `scripts/v3_environment_diagnostics.py` | `artifacts/v3_environment_diagnostics_mse` | Privileged noiseless full-information targets; not a bandit policy |
| Locked selected-feedback replay | `scripts/v3_replay_diagnostics.py` | `artifacts/v3_replay_diagnostics` | Four development worlds, two immutable logs, nine neural cells |
| Independent replay analysis | `scripts/analyze_v3_replay.py` | `artifacts/v3_replay_analysis` | Recomputed predictions and checkpoint hashes |
| Initial local step geometry | `scripts/v3_initial_step_geometry.py` | `artifacts/v3_initial_step_geometry` | Initialization only; no performance outcomes |
| Additional fitting on the same data | `scripts/v3_replay_budget.py` | `artifacts/v3_replay_budget` | Exploratory one-pass versus ten-pass SGD; no new labels |
| Online development | `configs/development_v3.yaml` | `runs/development_v3` | Complete ten-method matrix; candidate selection |
| Frozen online confirmation | `configs/confirmation_v3.yaml` | `runs/confirmation_v3` | One untouched seed cohort after selection, if eligible |

The first environment probe under `artifacts/v3_environment_diagnostics` is an earlier BCE/both-bias diagnostic. It retains its executed script and settings; do not confuse it with the matched MSE/hidden-only diagnostic. Intermediate versions of the retrospective audit remain local under `_initial` and `_v1`; `artifacts/v3_existing` is authoritative.

Raw online checkpoints and trajectories are local under ignored `runs/`. Raw replay logs, final parameter arrays, and evaluation predictions are local NPZ files and are excluded from version control. Their hashes are retained in tracked manifests/plans, and deterministic scripts recreate them. The code archive therefore includes compact evidence, scripts, settings and source snapshots, not all raw arrays. An artifact verifier needing raw files should be run after regenerating that cohort; do not mistake a missing local input for a failed numerical check.

Inspect each script's `--help` and its recorded plan for exact flags. The oracle MSE experiment precedes the v3 source freeze; its exact historical dependencies and reproduction checkout are documented in the [environment audit](v3_environment_audit.md). The executed MSE script differs from the preliminary diagnostic, and its plan binds that version. Install the optional PyTorch oracle dependency for the oracle capacity and initialization geometry checks.

```powershell
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
uv run --frozen ruff check src tests scripts
uv run --frozen neuralbandit sweep --config configs/development_v3.yaml --jobs 2 --output runs/reproduced_development_v3 --resume
```

Development and confirmation are separate scientific stages. Reproducing a previously frozen confirmation uses its recorded configuration; designing a new candidate requires new development and new untouched confirmation seeds. Do not regenerate a selection by inspecting final outcomes.

Online run seeds and direct diagnostic world seeds use different RNG namespaces. A run labeled 5000 is not the same world as an oracle/replay world labeled 5000. Comparisons are paired within each declared study only. The online saturation threshold is `1e-6`/`1-1e-6`; oracle/replay diagnostics use `.01`/`.99`. Keep these definitions visible when comparing tables.

The completed local evidence passed `scripts/verify_v3_evidence.py --output artifacts/v3_validation.json`: 2,169 distinct files matched their recorded hashes. This verifier expects the original local raw arrays and provenance paths; a fresh reproduction should generate its own analysis manifests. It checks artifact integrity, not scientific novelty or external validity.

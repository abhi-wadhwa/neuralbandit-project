# Portable submission reproduction

Run these commands from a source checkout or extracted code release using Python 3.12. All outputs use new directories. Original source, frozen plans and recorded evidence remain unchanged. Repeating a published experiment is a reproduction, not a new independent confirmation cohort.

## Quick installation and smoke check

```powershell
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python scripts/reproduce_submission.py smoke --output runs/reproduced_smoke
```

The smoke command runs the four small experiments in `configs/smoke.yaml`, generates a report and verifies its input/output integrity. It checks the execution path, not the paper's main results.

The separate portability test copies the required source/configuration files to an unrelated temporary directory, installs Python audit hooks, and executes the smoke there. The hooks deny reads and directory enumeration under the original project, except its `.venv` interpreter/dependencies. The test verifies the guard in the parent and a child process. This is process-level Python isolation, not an operating-system security sandbox.

```powershell
uv run --frozen python scripts/check_submission_portability.py --output artifacts/my_portability_smoke.json
```

## Reanalyse archived original results

For exact reanalysis, obtain the companion `neuralbandit-v3-raw-evidence.zip` from the project release. This is distinct from the small LaTeX source ZIP. It contains 1,424 checksummed original evidence files, including the development provenance required by the final analysis and the final raw checkpoints. The prepared archive is 425,384,569 bytes; its SHA-256 is:

```text
e82676023648d754c69613d28fd9b26cdacfa170060b31c763c046fbab603c09
```

Verify the download before extraction. Extract it into the matching source checkout root, retaining the relative paths. Existing tracked compact records in the matching release have the same bytes. Do not merge it into a modified scientific checkout and assume the identities will match.

```powershell
Get-FileHash neuralbandit-v3-raw-evidence.zip -Algorithm SHA256
Expand-Archive -LiteralPath neuralbandit-v3-raw-evidence.zip -DestinationPath . -Force
uv run --frozen python scripts/reproduce_submission.py archived --output runs/reanalysed_v3
uv run --frozen python paper/make_assets.py --confirmation-analysis runs/reanalysed_v3 --output-paper runs/reanalysed_v3/publication_assets
```

The wrapper infers the historical root from the frozen selection. It maps that root to the current checkout only for historical filename resolution. It never edits the selection, plan, source snapshot or analyzer. Every archived provenance hash is checked, and the unmodified analyzer still checks the scientific source, configuration identities, paired matrix, checkpoints, metrics, selection and testing family. The generated `portable_reanalysis.json` identifies the mapping, original hashes and numerical comparisons against the published tables.

The expected original root is a Windows path; the mapper handles Windows paths when running on another platform. It rejects paths outside the declared root, traversal and mismatching evidence. This cross-platform path parsing is unit-tested; the completed integration test was run on Windows, not on every operating system.

To run the full guarded relocation check, including original-result analysis and publication tables:

```powershell
uv run --frozen python scripts/check_submission_portability.py --evidence-archive neuralbandit-v3-raw-evidence.zip --output artifacts/my_full_portability_check.json
```

This test does not depend on the original project being present for data or source. Only its already-installed Python environment is reused. The original project path is deliberately denied in the relocated processes. Temporary directories are retained so the logs and outputs can be inspected.

For maintainers preparing a new copy of this unchanged original evidence archive:

```powershell
uv run --frozen python scripts/reproduce_submission.py export-archive --output dist/my-v3-evidence.zip
```

The export refuses changed evidence or an existing destination. ZIP metadata can make separately exported ZIP hashes differ even when every contained scientific file is identical; `evidence_manifest.json` binds the individual files.

## Recompute the complete v3 study from source

This route does not need the original raw evidence archive. The code release includes the original compact result tables, plans and source snapshot. It reruns the 200 development and 160 confirmation experiments with the original scientific settings and seeds, totalling 7.2 million rounds. Choose a worker count appropriate to the machine; one numerical thread is used per worker.

```powershell
uv run --frozen python scripts/reproduce_submission.py fresh --output runs/reproduced_v3 --jobs 2
```

The fresh workflow runs development, invokes the unchanged development analyzer, and requires the reproduced selection to remain `unweighted_mse`. It writes a separate confirmation reproduction plan with the new selection's byte hash and paths, preserving the original scientific settings and contrast family. Historical declaration timestamps are explicitly labeled historical. The original confirmation plan is never overwritten or presented as a newly registered study.

The unchanged final analyzer verifies the regenerated results using that new reproduction plan. The wrapper compares the scientific per-seed, method-mean and paired-comparison tables to the supplied originals, with absolute and relative tolerance `1e-8`. Wall-clock time and throughput columns are excluded. A different candidate, changed scientific identity or discrepant scientific result causes failure and needs investigation; the wrapper does not silently accept a different result. Timing is machine-dependent, and numerical platforms can expose reproducibility differences even under a fixed dependency lock.

The fresh full matrix has not been rerun solely as part of the portability repair. What was actually executed is documented below. The complete route is supplied separately from the tested compact smoke and exact archived reanalysis.

To typeset assets using the newly reproduced tables and checkpoints, while keeping the original earlier-study and offline-diagnostic tables:

```powershell
uv run --frozen python paper/make_assets.py --confirmation-analysis runs/reproduced_v3/confirmation_analysis --development-analysis runs/reproduced_v3/development_analysis --run-root runs/reproduced_v3/confirmation_runs --output-paper runs/reproduced_v3/publication_assets
```

The extractor also accepts `--root` and `--analysis-root` for a relocated code/evidence tree. The analysis root contains the named artifact subdirectories; the run root directly contains the confirmation run-ID directories. All numerical input hashes are retained in the new asset manifest. These options do not train or tune a learner.

## Historical oracle without Git history

The earlier privileged MSE capacity probe used a different historical committee dependency. A source ZIP cannot satisfy instructions that require an unavailable Git commit. The archived committee file and exact diagnostic script are sufficient to construct its isolated dependency tree from the included v3 source snapshot:

```powershell
uv run --frozen python scripts/reproduce_submission.py prepare-oracle --output runs/historical_oracle_checkout
```

This command verifies the recorded committee, generator and script hashes, copies the snapshot, and replaces the committee only inside the new isolated directory. It does not alter the current source. It records the expected NumPy/SciPy/PyTorch versions and the dependency-lock hashes in `historical_preparation.json`.

To execute that privileged diagnostic, change into the prepared directory, install the optional oracle dependency with `uv sync --frozen --extra oracle`, and run `uv run --frozen --extra oracle python scripts/v3_environment_diagnostics.py --output artifacts/reproduced_oracle_mse`. These are full-information offline probes, not new bandit results. Only preparation and its hashes were tested for this portability repair; new oracle training was not performed.

## Separate v4 direct-comparison study

The new direct original-versus-extension study is a separate scientific design. Its root-relative entry point is `scripts/evaluate_v4.py`; it does not reuse the v3 absolute-path selection manifest. Keep its frozen plan, configuration and executed script hashes intact. Read `docs/extension_v4_plan.md` and `artifacts/extension_v4_plan.json` before scheduling its matrix.

```powershell
uv run --frozen python scripts/evaluate_v4.py run --jobs 2 --input runs/reproduced_extension_v4
uv run --frozen python scripts/evaluate_v4.py analyze --input runs/reproduced_extension_v4 --output artifacts/reproduced_extension_v4_analysis
```

These commands describe the separate v4 workflow, not additional verification performed by the portability tests. Use its own report to determine whether its planned experiments completed and what they found. Do not run its `freeze` stage over an already frozen release or merge its observations into the earlier v3 confirmatory testing family.

## Completed validation and limitations

The recorded check is `artifacts/submission_portability_v4.json` (and its final follow-up if present). It establishes:

- Original-root access is denied in parent and child guard probes.
- A four-run relocated smoke completes and its generated report verifies.
- All 160 original confirmation observations can be reanalysed in the relocated tree, retaining the original provenance checks.
- Scientific per-seed results, method means and paired comparisons match the archived tables.
- All six generated LaTeX row files and the curve CSV are byte-identical, with both default and explicit input paths when recorded in the check.
- Targeted tests reject corrupt provenance, outside-root/traversal paths and changed scientific results; they preserve the original frozen analyzer/plan hashes and verify historical-oracle preparation.

It does not establish a fresh full 360-run rerun, identical timing on another machine, successful reproduction of the separate original-paper CoverType benchmark, or any additional claim of scientific novelty. Those tasks and their results must be reported separately. No package verification should be described as proving external validity.

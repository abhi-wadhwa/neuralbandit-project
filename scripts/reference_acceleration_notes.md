# Optional execution acceleration for the reference benchmark

The active optimization is a separately versioned NumPy execution route for NB3. It does not change its sampled models, action rule, reward updates, selector rule, seeds, source benchmark, horizon or method matrix. It computes only the sampled member/action predictions and batches the selector probability, categorical draw and update arithmetic. NB2 and the other comparison methods use the original execution function.

The original scientific package, configuration and reference-plan files remain unchanged. `artifacts/reference_v4_execution_amendment.json` binds the optional shim/launcher and numerical validation hashes. Each affected run has a separate `execution_provenance.json`, recording the initial round of each accelerated segment. The source fingerprint alone does not describe this optional execution route: cite both the original source identity and this amendment.

## Verification and measured improvement

- The initial probe compared 1,000 rounds each with and without hidden/output biases. Selected scores, decisions, pending observations, network weights, selector state and random-generator state were bitwise identical.
- The stronger continuation test copied two actual NB3 reference checkpoints at 500,000 rounds and continued each for 10,000 rounds under both execution routes. Every scientific checkpoint field and metric matched bit-for-bit; elapsed time and memory use were excluded. End-to-end speed ratios including loading/checkpoint writing were 1.489 and 1.493 on this contended machine.
- The deployment gate also tests unchanged selected-model NB2 behavior and NB3 checkpoint restoration over 400 rounds each. See `artifacts/reference_acceleration_tests.json` and `artifacts/reference_acceleration_checkpoint_validation.json`.
- These checks validate the stated cases. They are not a completed pairwise comparison of all 250 million rounds, and timings are not isolated hardware benchmarks.
- A separate gradient-buffer reuse prototype for NB2 matched 1,000 rounds but improved six interleaved timings by only about 1.3%. This is insufficient evidence of a useful speedup under contention. It was **not deployed**. Its output is under ignored `runs/reference_acceleration_nb2_probe/`.

## Commands

Verify the execution amendment without starting experiments:

```powershell
uv run --frozen python scripts/reference_acceleration_run.py verify
```

Resume the complete matrix, only after any existing reference launcher and its workers have stopped:

```powershell
uv run --frozen python scripts/reference_acceleration_run.py resume --jobs 2
```

The syntax is `--jobs 2`, with a space. Completion automatically invokes the unchanged reference analyzer. The unaccelerated route remains:

```powershell
uv run --frozen python scripts/reference_v4_study.py run --jobs 2
```

Do not run both routes against the same output directory concurrently. Both resume the same scientific run identities and valid atomic checkpoints. The original one-time `switch` command was used to migrate this workstation; it deliberately refuses to overwrite the amendment and should not be repeated.

On a new platform, run the local probe and selected-model/restore tests before choosing the fast route. The recorded validation was performed on Windows/AMD with the locked Python environment; it is not a certification of every NumPy binary or CPU. The standard route is available without the acceleration shim. Preserve generated local validation receipts and disclose any failure; do not relax exact-equality assertions to enable a faster run.

## Observed transition and monitoring

The verified original process tree was stopped leaf-first after backing up its valid atomic checkpoints. The initial accelerated segments resumed at 800,000 and 900,000 rounds. The switch record contains the exact PIDs, command lines, creation times, checkpoint rounds and hashes.

At the first post-switch check, the two checkpoints had advanced to 1,000,000 and 1,100,000 rounds. The coordinator was PID 16072 (thin launcher PID 25296), with workers 8836 and 44276; their observed resident sets were approximately 164 and 168 MiB. PIDs are historical observations and must be revalidated before any process operation. The stderr log was empty, and amendment/source/config verification passed.

Current metadata: `artifacts/reference_acceleration_process.json`.
Initial accelerated logs: `artifacts/reference_acceleration_run2.stdout.log` and `.stderr.log`.
Completion record: `artifacts/reference_acceleration_completion.json` (created only after all runs and analysis complete).

Do not edit any file listed under the amendment's `bound_files` while the sweep runs: workers check these hashes before and after each run. The original core-source freeze remains in force.

## Increasing worker count

Once the extension study frees its two workers, additional reference workers may reduce the remaining wall time without changing the scientific design. Measure available physical memory for at least 45 seconds first. Later supervision found initialization peaks near 465 MiB per worker, substantially higher than steady working sets; the earlier 250 MiB assumption was therefore too low. The operational transition helper budgets at least 500 MiB per new worker and requires a further 256 MiB reserve after adding back the resident memory released by stopping the old workers. Use the smallest observed available memory, including a fresh check. This conservative estimate is an operating guideline, not a scientific threshold or a guarantee against paging.

`scripts/reference_acceleration_supervision.py` creates read-only resource receipts. `scripts/reference_acceleration_transition.py` inspects the live process tree and proposed memory budget by default; its explicit `--execute` option performs the checkpoint-preserving stop and hidden restart only when that gate passes. Neither changes any file bound by the execution amendment. Preserve each observation and transition under a new output path. The transition records checkpoint hashes/rounds, exact stopped processes, startup command, logs, and the new coordinator receipt.

To change concurrency, read the current coordinator record, verify its command line and its actual descendant tree, preserve and validate the latest atomic checkpoints, then stop only those verified workers and coordinator, leaf-first. Confirm no old writer remains. Record the process-tree and checkpoint transition separately. Restart the same amended launcher with `resume --jobs 4`; never start a second pool while the first is alive. A Windows venv can add a thin parent launcher, so verify parentage rather than relying only on a previously reported PID. Do not stop unrelated user applications to obtain resources.

Mixed original/accelerated segments mean elapsed seconds remain descriptive execution totals. They should not be used as an isolated comparative claim about algorithm efficiency.

## Validated numerical-thread startup environment

The runner already limits numerical computation to one thread per worker. On this Windows installation, importing NumPy and SciPy before that limit still created two 16-thread OpenBLAS pools and approximately 1.06 GB of private committed memory per process. Setting `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before importing the numerical libraries reduced the measured import-stage private commit to approximately 46.6 MB. This is committed memory, not a claim of a 1 GB reduction in resident RAM; the observed resident reduction was about 2.4 MB.

`scripts/reference_acceleration_thread_startup.py` validates this environment change in separate processes and isolated outputs. Two copied active NB3 checkpoints at 1.9 million and 1.8 million rounds continued for 2,000 rounds each. NB2, LinUCB, linear CTS, and Banditron each ran 1,000 fresh rounds with their frozen reference configurations. All six comparisons matched the full scientific checkpoint state and metrics bit-for-bit, excluding the same three timing/memory fields as the earlier validation. The receipt is `artifacts/reference_acceleration_thread_startup_validation.json`. This finite validation does not compare all 250 million planned rounds.

The original transition helper accepts `--thread-startup-validation artifacts/reference_acceleration_thread_startup_validation.json`. It verifies the receipt, source, plan, original amendment, validation script, and tested environment before launching. When applied, it records the inherited settings and coordinator in a separate `artifacts/reference_execution_environment_*.json`; it does not rewrite the original execution amendment. Without a corresponding application receipt, the environment is validated but has not been applied to that pool. That original helper retains its physical startup-memory gate. The later commit-budget helpers below record separate operating rules.

The setting was applied at 2026-12-03 08:44 UTC with a checkpoint-preserving increase from two to three workers. The separate receipts are `artifacts/reference_worker_transition_01.json` and `artifacts/reference_execution_environment_20261203T084454Z.json`. Initial post-start private commit was approximately 158–197 MB per worker, with about 1.21 GiB physical memory still available. Those are observations from one transition, not guarantees for another machine. The active process record remains the authoritative current PID source.

At 08:48 UTC a further 55-second observation sustained 4.42–4.69 GiB available memory and about 41% system CPU. The verified pool was safely increased from three to six workers with the same startup environment. `artifacts/reference_worker_transition_02.json` and `artifacts/reference_execution_environment_20261203T084814Z.json` preserve that transition; its pre-stop budget retained about 2.10 GB beyond the six-worker startup allowance. Initial available memory after the restart was about 4.26 GiB. No scientific or execution-amendment file changed.

For a later manual resume after stopping the verified existing pool, preserve the validated startup environment explicitly:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --frozen python scripts/reference_acceleration_run.py resume --jobs 6
```

Choose concurrency from current resource observations. These three settings apply to the launched process tree; they do not modify installed dependencies or the scientific configuration.

## Resource backoff and single-worker continuation

Later foreground application allocations pushed direct Windows committed memory to approximately 44.0 GB against a 44.55 GB commit limit. At 21 million checkpointed rounds, the verified reference process tree was stopped after preserving and validating its atomic checkpoints. The reason, exact processes, immutable checkpoint hashes and rounds are in `artifacts/reference_acceleration_20261203T0912_resource_hold.json`. No user applications were stopped. The old completion supervisor observed the intentional stop; its state and logs were preserved under `reference_acceleration_watch_before_resource_hold_20261203T0912*` before a new supervisor started.

After the extension study released its workers, direct commit headroom recovered above 4 GiB while physical memory remained constrained. `scripts/reference_acceleration_resume_held.py` records a separate operating-rule amendment: permit one BelowNormal worker when sustained and fresh commit headroom exceed 3 GiB, treating physical availability as a performance constraint and allowing temporary startup paging. This replaces the earlier arbitrary physical-reserve veto only for the monitored single-worker continuation. The observed startup peak was 463.6 MiB; steady RSS was approximately 202 MiB. The source, methods, seeds, horizons, checkpoint states and numerical-thread settings remain unchanged. The run resumed at 09:25 UTC; `artifacts/reference_worker_transition_03.json` and its health receipt bind that event.

`scripts/reference_acceleration_recovery_observe.py` samples physical memory and **free system commit**, using the locked Windows psutil backend and the same quantities checked against Windows performance counters. The public `psutil.swap_memory().free` value is not commit headroom: an earlier operational estimate incorrectly interpreted it as such and was corrected after reading the direct counters. The low-resource continuation is monitored for renewed commit pressure below 1 GiB or execution errors. Scheduling and paging affect elapsed time, so mixed-stage runtimes remain descriptive rather than an isolated speed comparison.

## Parallel commit budgets and current pool

At 09:31 UTC, sustained direct commit headroom supported three BelowNormal workers. The separately versioned `scripts/reference_acceleration_commit_transition.py` replaced the preceding single-worker operating rule for that pool. It requires at least 4 GiB sustained and fresh commit headroom and at least 2 GiB projected headroom after accounting for released old-process memory, a 500 MiB startup allowance per new worker, and a 64 MiB coordinator allowance. Physical availability remains a performance metric; it is not a separate startup veto under this rule. The explicit commit-pressure stop floor remains 1 GiB.

The transition preserved 21.6 million checkpointed rounds. `artifacts/reference_worker_transition_04.json`, its health receipt, and `artifacts/reference_execution_environment_20261203T093148Z.json` bind the event and its operating evidence. The first completed NB3 continuations in this phase measured approximately 1,367–1,426 rounds per second per worker over 0.5–0.7 million steps each. These are descriptive rates under changing foreground load, not comparative scientific runtime results. A subsequent multi-minute observation dipped to 3.87 GiB commit headroom, so the three-worker pool was retained rather than forcing an additional increase.

At 09:46 UTC, a later sustained window held at least 4.53 GiB direct commit headroom with approximately 61% system CPU. `scripts/reference_acceleration_commit_transition_v2.py` applies the same commit budgets to four through six workers. Five was selected to retain more startup reserve and CPU headroom than six. The resulting phase used five BelowNormal workers; its later resource backoff and recovery are recorded below. `artifacts/reference_worker_transition_05.json`, its health receipt, and `artifacts/reference_execution_environment_20261203T094632Z.json` bind this transition. All five workers produced new valid checkpoints. Initial continuations measured approximately 1,051–1,115 rounds per second per worker over 0.3–0.4 million rounds, or roughly 5,400 rounds per second in aggregate. Direct commit headroom subsequently remained above 4.6 GiB in the observed minute. These timings reflect shared-machine load and are not a matched algorithm-efficiency experiment.

For this workstation, use the authoritative `artifacts/reference_acceleration_process.json` and the live resource/completion-supervisor receipts to identify the active pool. The manual `--jobs 6` command above is a restart example only after the prior verified pool has stopped; it does not independently enforce the recorded priority and resource gate. Audited concurrency changes should use the appropriate versioned transition helper with a fresh immutable resource observation. The final independent checker verifies the complete sequence of environment, transition, checkpoint-health and operating-rule receipts, including the latest coordinator identity, before allowing publication assets. The applied helpers remain unchanged; historical numerical and operational validation receipts are preserved under distinct versioned paths.

## Second resource backoff and six-worker recovery

At 10:42 UTC, unrelated system allocations rapidly reduced direct commit headroom from about 4.7 GiB to 0.987 GiB, crossing the documented 1 GiB stop floor. The verified five-worker tree was stopped leaf-first after copying its atomic checkpoints. Checkpoint validation after the stop preserved 46.9 million rounds without a scientific failure. `artifacts/reference_acceleration_20261203T1042_resource_hold.json` records the observation, exact stopped processes, copied checkpoint hashes, and restored identities. Foreground applications were left untouched. The completed five-worker phase advanced from 25.1 to 46.9 million checkpointed rounds over 3,379.25 seconds, approximately 6,451 aggregate rounds per second under the observed shared-machine load.

A subsequent 55-second observation sustained at least 7.47 GiB direct commit headroom, 4.82 GiB physical availability, and about 10% background CPU. At 10:44:54 UTC the same experiment resumed with **six BelowNormal workers**. `scripts/reference_acceleration_resume_held_v2.py` is a separate recovery helper for four through six workers. It uses the existing parallel commit budget: at least 4 GiB sustained and fresh headroom, a 500 MiB allowance per worker plus 64 MiB for the coordinator, and at least 2 GiB projected reserve. Because the old pool has already exited, its memory is not counted as releasable again. The 1 GiB stop floor remains unchanged. The original applied helpers and all scientific files remain immutable.

`artifacts/reference_worker_transition_06.json` and `artifacts/reference_execution_environment_20261203T104453Z.json` bind this recovery. The previous supervisors had observed the intentional stop and exited; their states and logs were preserved under names ending in `before_resource_hold_20261203T1042` before new supervisors started. The authoritative process metadata and latest supervision receipts identify the current pool. Timings across all execution phases remain descriptive and must not be used as a controlled algorithm-speed comparison.

# Reproducing the follow-up studies

Use this guide with the private project repository and its accompanying raw-evidence release assets. All commands run from the repository root with Python 3.12 and the committed dependency lock. Read the protocols before allocating compute; the full reference alone is 250 million online rounds.

## Install and verify the code

~~~powershell
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python presentation/demo.py
~~~

The demo is a compact software check, not an additional scientific study. The optional independent PyTorch gradient oracle uses the locked oracle extra:

~~~powershell
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
~~~

Do not edit scientific source, dependencies, executed study scripts, or frozen configurations while reproducing a study. Preserve the recorded plans; do not rerun freeze stages over a release. Choose new output names. Run one launcher per output tree.

## Prepare the real dataset and source document

~~~powershell
uv run --frozen neuralbandit data prepare --dataset covtype --output data/covtype
uv run --frozen python scripts/fetch_source_paper.py
~~~

CoverType is attributed to Jock Blackard (1998), UCI Machine Learning Repository, DOI10.24432/C50K5N, CC BY4.0. The cache is checksummed. Reference preprocessing uses all contexts transductively; extension preprocessing excludes a fixed10% calibration partition. These are distinct contracts. Source-PDF acquisition verifies the exact archived document hash.

## Route A: reanalyse the supplied archived observations

Extract the study-specific raw-evidence ZIPs **into the repository root**, preserving the internal runs/ paths. For the reference, extract all ten method/condition shards. Plans and compact published results are already in the source release; raw checkpoints are release assets rather than Git blobs. Verify the release file hashes and each archive's internal file manifest before analysis.

The original 160-run V3 weighting confirmation has a separate archived portability workflow in [SUBMISSION_REPRODUCTION.md](SUBMISSION_REPRODUCTION.md). The following commands concern the later studies.

### Direct comparison and broader tasks

~~~powershell
uv run --frozen python scripts/evaluate_v4.py analyze --input runs/extension_v4 --output artifacts/reanalysed_extension_v4
uv run --frozen python scripts/compare_followup_results.py --study extension --analysis artifacts/reanalysed_extension_v4 --output artifacts/my_extension_table_comparison.json
~~~

The frozen analyzer validates all600 run identities, completed trajectories, selected-feedback metadata and shared worlds before recomputing its24 comparisons. The separate publication checker can audit the original analysis against its original inputs; consult its --help for custom paths and choose a new receipt.

### Committee-size development and confirmation

~~~powershell
uv run --frozen python scripts/optimize_v5_committee.py analyze-development --input runs/optimization_v5_development --output artifacts/reanalysed_optimization_v5_development
uv run --frozen python scripts/optimize_v5_committee.py analyze-confirmation --input runs/optimization_v5_confirmation --output artifacts/reanalysed_optimization_v5_confirmation
uv run --frozen python scripts/compare_followup_results.py --study committee-development --analysis artifacts/reanalysed_optimization_v5_development --output artifacts/my_committee_development_comparison.json
uv run --frozen python scripts/compare_followup_results.py --study committee-confirmation --analysis artifacts/reanalysed_optimization_v5_confirmation --output artifacts/my_committee_confirmation_comparison.json
uv run --frozen python scripts/optimize_v5_verify.py --output artifacts/my_archived_committee_independent_check.json
~~~

The last command independently checks the published confirmation analysis against the original archived raw summaries. It does not substitute a new analysis path. Development and confirmation remain separate; the selected committee's superiority over full15 was **not supported by the locked confirmation rule**.

### Historical reference observations

~~~powershell
uv run --frozen python scripts/reference_v4_study.py analyze --analysis-output artifacts/reanalysed_reference_v4
uv run --frozen python scripts/compare_followup_results.py --study reference --analysis artifacts/reanalysed_reference_v4 --output artifacts/my_reference_table_comparison.json
uv run --frozen python scripts/check_reference_v4.py --output artifacts/my_archived_reference_independent_check.json
~~~

The independent checker audits the **recorded execution**, including the exact original NB3 acceleration amendment, checkpoint transitions, provenance segments, dataset identities, source comparison and25,000 curve points. It uses the published analysis at its recorded location and must not be described as a generic fresh-platform certification. The source-comparable final100k accuracy is separate from cumulative perfect-label mistakes. The historical offline classifier's per-example predictions are unavailable.

## Route B: run new executions of the frozen configurations

Do this in a clean checkout without extracted raw runs if the intention is to recompute rather than resume archived observations. The compact published analysis directories remain useful comparison targets.

### Direct comparison

~~~powershell
uv run --frozen python scripts/evaluate_v4.py run --jobs 2 --input runs/reproduced_extension_v4
uv run --frozen python scripts/evaluate_v4.py analyze --input runs/reproduced_extension_v4 --output artifacts/reproduced_extension_v4_analysis
uv run --frozen python scripts/compare_followup_results.py --study extension --analysis artifacts/reproduced_extension_v4_analysis --output artifacts/my_fresh_extension_comparison.json
~~~

This executes600 runs/18 million rounds. It does not select or retune a candidate.

### Committee-size study

~~~powershell
uv run --frozen python scripts/optimize_v5_committee.py run-development --input runs/reproduced_optimization_v5_development
uv run --frozen python scripts/optimize_v5_committee.py analyze-development --input runs/reproduced_optimization_v5_development --output artifacts/reproduced_optimization_v5_development
uv run --frozen python scripts/compare_followup_results.py --study committee-development --analysis artifacts/reproduced_optimization_v5_development --output artifacts/my_fresh_committee_development_comparison.json
uv run --frozen python scripts/optimize_v5_committee.py run-confirmation --input runs/reproduced_optimization_v5_confirmation
uv run --frozen python scripts/optimize_v5_committee.py analyze-confirmation --input runs/reproduced_optimization_v5_confirmation --output artifacts/reproduced_optimization_v5_confirmation
uv run --frozen python scripts/compare_followup_results.py --study committee-confirmation --analysis artifacts/reproduced_optimization_v5_confirmation --output artifacts/my_fresh_committee_confirmation_comparison.json
~~~

These commands reproduce the already frozen80-run development and160-run confirmation configurations, totalling4 million rounds, with one worker. The confirmation plan binds the original recorded selection. Inspect the reproduced development selection and require the same candidate before continuing; a changed selection or scientific table is a reproducibility discrepancy, not permission to silently refreeze the published study. Any new method-selection investigation requires separate plans and fresh evaluation seeds.

### Historical reference

~~~powershell
uv run --frozen python scripts/reference_v4_study.py run --jobs 2 --analysis-output artifacts/reproduced_reference_v4
uv run --frozen python scripts/compare_followup_results.py --study reference --analysis artifacts/reproduced_reference_v4 --output artifacts/my_fresh_reference_comparison.json
~~~

This original, unaccelerated route executes100 runs/250 million rounds and automatically analyzes on completion. The output run tree is runs/reference_v4. The explicit new analysis-output is essential because the published analysis directory already exists in the release. The same run command resumes valid checkpoints if interrupted.

A fresh standard execution does **not** have the historical accelerated execution's transition metadata. Do not manufacture that metadata or apply the archive-only independent checker as though those historical transitions occurred again. The frozen analyzer checks new run identities and outcome arrays; the comparison command checks their scientific per-seed tables against the published ones. The optional acceleration route has additional platform-validation requirements in [reference_acceleration_notes.md](../scripts/reference_acceleration_notes.md). The standard route avoids depending on that platform-specific optimization.

## Interpreting reproduction checks

The table-comparison utility requires the complete expected method/task/seed matrix and compares all per-seed scientific columns, with absolute and relative tolerance 1e-8 for continuous numeric outcomes. Identity and count fields must match exactly; nonfinite outcomes are rejected. The committee-development command also requires agreement on eligibility and the selected candidate. Wall time, throughput and peak RSS are excluded. It reports hashes, compared columns and maximum discrepancy. It does not certify every round's equality, reproduce historical timestamps, or turn a fresh rerun into independent confirmation of a new hypothesis.

The completed local portability test was the guarded V3 archived reanalysis plus compact fresh smoke. Follow-up archived reanalyses and final validation receipts document any additional checks actually executed. The provided full fresh routes are not a claim that all studies were rerun on a second machine. Numerical platforms can expose discrepancies despite a fixed dependency lock; investigate a failure rather than loosening the tolerance to obtain agreement.

## Build and review deliverables

~~~powershell
./paper/build.ps1
./presentation/build.ps1
~~~

The paper build creates the main ACM-format PDF and its detailed supplement. The talk is editable LaTeX Beamer with a PDF output. Compiling uses included numerical assets and does not run experiments. Main-source entry points are paper/main.tex, paper/supplement.tex and presentation/main.tex. Author and affiliation details remain intentionally editable and deferred.

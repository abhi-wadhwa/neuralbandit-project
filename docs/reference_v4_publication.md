# Reference publication assets and class-imbalance diagnostic

The publication extractor is `scripts/reference_v4_publication.py`. It does not train learners, change the frozen analyzer, or select experiments. It generates final assets only after the independent 100-run reference gate passes and revalidates the hashes of the evidence bound by that gate.

Check readiness without making figures:

```powershell
uv run --frozen python scripts/reference_v4_publication.py --status
```

Until the full reference experiment, original analysis and independent validation finish, this reports pending status. Calling the extractor without a valid gate raises an error before creating the publication directory. The missing-gate refusal was tested while the experiment remained active.

After completion:

```powershell
uv run --frozen python scripts/check_reference_v4.py
uv run --frozen python scripts/reference_v4_publication.py
```

The independent checker now verifies all 25,000 reported curve points against the raw reward/mistake checkpoints, as well as the table quantities and paired intervals. Publication output goes to a new `artifacts/reference_v4_publication` directory:

- `reference_mistake_curves.pdf`: vector two-panel stationary/drift figure.
- `reference_mistake_curves.png`: high-resolution preview of the same figure.
- `source_accuracy_comparison.csv`: source and reproduced final-100k accuracy in consistent percent units, seed SD in percentage points, and reproduced-minus-source differences.
- `source_accuracy_rows.tex`: five LaTeX table rows for NB2, NB3, LinUCB, CTS and Banditron.
- `captions.txt`: the precise figure/table captions, including comparator and uncertainty limitations.
- `manifest.json`: gate, input/script and output hashes, exact scope and analytic-baseline definition.

The LaTeX row columns are: method; source stationary accuracy (%); reproduced stationary mean plus/minus sample SD (%); stationary difference (percentage points); reproduced drift mean plus/minus sample SD (%). Source drift percentages are not invented.

The figure includes the five learned methods with mean plus/minus one sample SD over ten seeds, and a separately dashed uniform-action analytic expectation `(6/7)*t`. There is no fabricated variance band for that analytic reference. The vertical axis is perfect-label mistakes, not the source paper's unavailable offline-classifier regret. Figure completion establishes a completed reproduction attempt; it does not establish agreement with the original result. Visually inspect the actual final PNG before incorporating it in the paper.

## Exploratory class-balanced accuracy: feasibility and plan

The plan is frozen in `artifacts/reference_v4_class_balance_plan.json`. It was declared after reference execution began and partial aggregate rewards existed, but before computing or inspecting class-specific correctness. It is explicitly an exploratory diagnostic outside all previously frozen inferential families.

Exact reconstruction is feasible without retraining or replaying any learner. The cache stores zero-based true labels. Each recorded world supplies the permutation seed/hash, starting offset, fixed wraparound and circular change boundaries. Reconstructing the true class at time `t`, then grouping the already recorded binary correctness rewards by that class, gives class support and per-class recall. Their unweighted seven-class average is balanced accuracy. The weighted average must reproduce the existing micro accuracy.

The declared window is the final 100,000 rounds only. It lies entirely within the final reference regime, so circular label rotation is a fixed bijection: macro recall is the same whether class names are expressed as original cover types or their current action labels. Report all seven class supports/recalls and equal-seed mean/SD for every method and condition. If a class has zero support, report balanced accuracy as unavailable instead of dropping that class. Do not choose a different window after seeing results or replace the original accuracy endpoint.

`scripts/reference_v4_label_reconstruction.py` verified the indexing path at **2,134 positions**, including random times, stream-wrap points and drift boundaries. It checked cached-label and permutation hashes for two actually recorded worlds and used the unchanged source environment's reward-label pathway with broadcast dummy context storage. No learner ran, no correctness trajectory was read, and no class-specific outcome was computed. Controlled drift-boundary probes validate indexing; they are not completed drift experiments. Receipt: `artifacts/reference_v4_label_reconstruction_validation.json`.

This reconstruction supports recall/balanced accuracy because a correct prediction is fully determined by the reward and true class. It does **not** recover the wrong predicted class on mistakes. Full confusion matrices, precision and F1 cannot be reconstructed from these reward-only checkpoints without additional action information. No such claim is planned.

The separate extractor is implemented in scripts/reference_v4_class_balance.py. It preserves the plan, verifies each final run's actual manifest and permutation, rechecks the 100-run independent gate, and retains the exploratory label. Its deterministic fixture verifies support, correctness, recall, macro/micro aggregation, missing-class behavior and rejection of nonbinary rewards. After the complete reference gate passes, run:

~~~powershell
uv run --frozen python scripts/reference_v4_class_balance.py --self-test
uv run --frozen python scripts/reference_v4_class_balance.py
~~~

Outputs include all700 class/seed cells,100 seed summaries, ten method/condition summaries,70 per-class summaries and input/output hashes. A missing class makes macro recall unavailable rather than changing the class set. The extractor refuses existing output directories. Class-specific results remain unavailable until the complete experiment and this command finish.

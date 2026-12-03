# V5 committee efficiency results

**The compact candidate reduced parameter count and observed mean regret, but did not satisfy the predeclared confirmation rule.** The complete fixed study ran 80 development and 160 confirmation experiments, totalling four million rounds. No candidates, seeds or stopping rules were added after outcomes. Scientific source remains `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653`.

The [protocol](optimization_v5_plan.md), [development plan](../artifacts/optimization_v5_development_plan.json) and [confirmation plan](../artifacts/optimization_v5_confirmation_plan.json) preserve the before-outcomes design. Four tasks cross stationary/irregular streams and default/high nonlinear scale. Development uses five seeds at 10,000 rounds; confirmation uses ten fresh seeds at 20,000 rounds. This horizon transfer was declared before development outcomes.

## Development selection

| Method | Equal-task regret/round | Members | Trainable reward parameters |
|---|---:|---:|---:|
| Full15 UNW anchor | .163368 | 15 | 79,821 |
| Three widths, one rate | .182972 | 3 | 19,110 |
| One width, three rates | **.155930** | 3 | 11,025 |
| Single width25/rate.01 | .205251 | 1 | 3,675 |

The fixed rule selected width25 with rates `.001`, `.01` and `.1`, all with unweighted MSE, no biases and the existing EXP3 selector. Its development score is 4.55% below the full15 anchor. The three-width and single-model alternatives had worse mean regret. Runtime played no role in selection, and no alternative grid was tried after these results.

## Independent confirmation

Entries below are mean cumulative expected pseudo-regret over ten seeds at 20,000 rounds. The aggregate averages four task outcomes within each seed before averaging seeds; it is not a forty-independent-replicate analysis.

| Task | Full15 UNW | Selected three-rate UNW | Matched conditional NB2 | LinUCB |
|---|---:|---:|---:|---:|
| Equal-task aggregate | 3210.67 | 3068.04 | 4509.15 | **2246.78** |
| Irregular, default scale | 3118.75 | 2959.94 | 4131.18 | **2889.08** |
| Irregular, high scale | 4849.35 | 4728.66 | 6453.69 | **4075.16** |
| Stationary, default scale | 1917.69 | 1746.31 | 3048.79 | **671.35** |
| Stationary, high scale | 2956.90 | 2837.24 | 4402.95 | **1351.53** |

The declared primary aggregate reduction is **142.6340 (4.4425%)**, with paired whole-seed bootstrap 95% interval **[14.6556, 250.0549]**. The selected candidate wins **8 of 10** seed clusters, with exact sign **p=.109375**. The rule required a positive mean, a strictly positive interval, and sign p below .05. The third requirement fails, so **primary_supported=false**.

The positive mean interval and nonsignificant sign test are not logically inconsistent: they address different questions. The mean reduction is suggestive, but it cannot be reported as meeting the predeclared support rule. We did not specify or test a noninferiority margin, so the result also does not establish statistically equivalent or preserved regret. No extra seeds were added to change the decision.

### Selected candidate versus full15

Positive reductions favor the smaller committee. Task intervals are unadjusted; task p-values below are adjusted within the entire fourteen-test secondary family.

| Task | Reduction | Relative reduction | 95% interval | Wins/10 | Holm p |
|---|---:|---:|---|---:|---:|
| Irregular, default | 158.81 | 5.09% | [-72.66, 341.19] | 8 | .546875 |
| Irregular, high | 120.70 | 2.49% | [5.90, 213.80] | 8 | .546875 |
| Stationary, default | 171.38 | 8.94% | [-53.94, 329.04] | 8 | .546875 |
| Stationary, high | 119.65 | 4.05% | [29.22, 218.06] | 6 | 1.0 |

None of these four task-specific contrasts survives the declared correction. Lower observed means in every task do not establish robustness across seeds or task populations.

### Other controls

The compact candidate has **1441.12 less** aggregate regret than matched conditional NB2 (**31.96%**, interval **[1298.02,1571.46]**). It wins all ten paired seeds in the aggregate and in each task. All five NB2 contrasts have Holm-adjusted p **.02734375**. The individual task reductions are 1171.24, 1725.04, 1302.48 and 1565.71 for irregular-default, irregular-high, stationary-default and stationary-high respectively. This is a direct comparison of the complete methods; it does not isolate bank size from the change in reward weighting. Matched NB2 uses the study's rates and exploration settings, rather than the original paper's source-parameter settings.

LinUCB remains stronger. The candidate has **821.25 more** aggregate regret (interval for the extra regret **[628.27,1029.81]**) and loses all ten aggregate seed pairs; adjusted p **.02734375**. The candidate's extra regret is 70.85 irregular-default, 653.49 irregular-high, 1074.96 stationary-default and 1485.71 stationary-high. The irregular-default comparison is inconclusive (candidate-minus-LinUCB interval **[-144.97,336.92]**, four candidate wins, adjusted p **1.0**). The other three favor LinUCB in all ten pairs and survive correction. Do not say LinUCB won every individual seed in every task.

## Efficiency and interpretation

The compact bank has **11,025** trainable reward weights versus **79,821**, an exact **86.1878% reduction**, and three committee members versus fifteen. This count excludes selector state, nontrainable bias arrays and transient buffers; it is not a measured resident-memory reduction.

Mean elapsed seconds per 20,000-round stream were **7.9284** for full15 UNW, **2.9539** for the selected three-rate bank, **8.2001** for matched NB2 and **1.1414** for LinUCB. The compact bank used **62.7431% less observed elapsed time** than full15 UNW, a ratio of **2.6841**. These are descriptive shared-host timings with concurrent research work and diagnostic overhead. Method blocks were not a randomized isolated hardware benchmark, so do not present the ratio as a general speed guarantee.

Shrinking the bank changes initialization, the model-selection problem, the effective EXP3 update through its member count, sampled-model decisions and subsequent observed feedback. It therefore measures a total algorithm effect. It does not show that physically deleting fixed trained members alone improves regret, nor identify the mechanism of the mean reduction. The smaller bank is an experimental efficiency candidate; the confirmed v3 reward-weighting result should remain separate from this unsuccessful composite confirmation decision.

## Integrity and reproducibility

- The complete development and confirmation matrices passed the frozen analyzer's coverage, source/configuration, checkpoint, bounded-trace, summary-agreement and paired-world checks.
- [Independent verification](../artifacts/optimization_v5_verification.json) recomputed all fifteen contrasts from the per-seed table without the project's bootstrap, sign-test or Holm helpers. It also checked raw summaries and parameter counts. All fourteen Holm adjustments matched; the largest numerical discrepancy was **5.0e-11**.
- The executed study script SHA-256 remains `f5bfd051c7d6c56a705a384820b56ed80c3d6b0b8532bd055cb2bd34dc1c7cb7`; it was not edited after the development freeze.
- [Confirmation per-seed data](../artifacts/optimization_v5_confirmation_analysis/per_seed.csv), [method means](../artifacts/optimization_v5_confirmation_analysis/method_means.csv), [paired comparisons](../artifacts/optimization_v5_confirmation_analysis/paired_comparisons.csv) and [full report](../artifacts/optimization_v5_confirmation_analysis/review.md) retain all outcomes. Raw checkpoints remain in the corresponding local `runs/optimization_v5_*` directories.

The implemented freeze/run/analyze stages are in `scripts/optimize_v5_committee.py`; verification is in `scripts/optimize_v5_verify.py`. Original studies and their inference families were not modified or pooled. Any future larger confirmation, alternative architecture, noninferiority claim or new task family requires a separately declared design; this study ends at its fixed budget.

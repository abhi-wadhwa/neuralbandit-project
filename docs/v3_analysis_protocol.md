# V3 selection and final analysis protocol

This protocol implements the frozen [V3 development design](v3_development_plan.md). Development and final evidence remain separate; the analysis never opens final seed directories to select a candidate. The source snapshot, resolved experiment matrix, analyzer, imported script helper, and this protocol are hashed before final evaluation.

## Development selection

Use exactly the declared two environments, seeds 5000–5009, and ten methods. The eight eligible labels are `normalized_mse`, `normalized_mse_hidden`, `normalized_bce`, `normalized_bce_hidden`, `unweighted_mse`, `unweighted_mse_hidden`, `unweighted_bce`, and `unweighted_bce_hidden`. The neural anchor is `v2_marginal`; `linucb` is an external benchmark and cannot be selected.

For each eligible method, average final pseudo-regret divided by horizon across seeds within each environment, then average those two environment means equally. Select the smallest score, breaking exact ties lexicographically by label. Select **no candidate** if that minimum is not strictly smaller than the anchor's score. Saturation, prediction error, runtime, single-environment results, and individual expert scores cannot change this rule. Development uncertainty estimates are descriptive; development selection is not a hypothesis confirmation.

`selection.json` records eligibility, candidate label and full agent config, score/ranking, anchor score, all agent configuration hashes, source hash, resolved-config hash, input artifact hashes, analyzer/helper/protocol hashes, and the mechanically enumerated final controls and regret pairs. It is never overwritten. An ineligible result ends this selection route.

## Final matrix and primary comparison

If eligible, evaluate once on seeds 6000–6019 with unchanged settings and horizon. Include the selected candidate, `v2_marginal`, `normalized_mse`, the selected candidate's exact opposite-weighting counterpart with matching loss/bias settings, and `linucb`. Deduplicate identical labels. The opposite of `normalized_bce_hidden`, for example, is `unweighted_bce_hidden`.

Primary endpoint: final cumulative pseudo-regret in `synthetic_irregular`, anchor minus candidate. Positive values favor the candidate. Resample whole paired seed differences with 10,000 percentile-bootstrap draws, analysis seed 1729, yielding a 95% interval. Also report the mean, each seed's difference, wins/ties/losses, and the exact two-sided sign test with ties removed. The sign test targets sign balance, not the mean-effect null.

The frozen primary support rule requires all three: positive mean effect, bootstrap lower endpoint above zero, and exact sign p < .05. Failure of any criterion does not authorize another seed cohort, tuning, or a changed primary endpoint. A favorable result applies only to this declared short synthetic setting.

## Secondary family, fixed before final outcomes

For each environment, include these directed **regret** comparisons:

1. Every non-anchor method versus `v2_marginal`.
2. The selected candidate versus every other non-anchor control, including the opposite-weighting control, the scale-only control, and LinUCB, after deduplication.

Remove the single irregular candidate-versus-anchor primary comparison. Apply Holm correction once to the exact sign p-values of the remaining comparisons. This yields nine secondary tests when the candidate/control set deduplicates to four methods, or thirteen when five distinct methods remain. `selection.json` enumerates the pairs and count; the final plan must freeze the same count. Bootstrap intervals remain unadjusted descriptive intervals.

Realized reward is reported for the same pairs, but remains descriptive and is outside the regret Holm family. Runtime, memory where available, prediction error, saturation, action disagreement, and actual parameter-step diagnostics are also descriptive. There is no search for whichever endpoint gives significance.

## Integrity and metric definitions

The analyzer fails on incomplete manifests, failed/paused runs, duplicate replicates, nonfinite counters, mixed source versions, different paired data hashes, incompatible horizons/regret definitions, or a mismatch with the frozen resolved-config hash. It verifies the source snapshot file mapping and reproduces the runner's source hash from `src`, `pyproject.toml`, and `uv.lock`. It recomputes run/config identities and checks that one algorithm label has one agent configuration across seeds and environments.

Final analysis also verifies the exact selection-file hash frozen in the final plan, development input hashes, unchanged candidate/control configurations, analyzer/helper/protocol hashes, and disjoint, exact final seeds. Environment, horizon, logging budget, and all experiment-independent scientific settings must match development; only experiment/track identity and seed cohort change. Summary metadata must agree with its hashed configuration. A plan mismatch is an error, not a warning that can be ignored. Checkpoint loading is restricted operationally to trusted locally generated pickle artifacts.

Checkpoint reward/regret arrays must match the completed summary. Quarter metrics use the first and last floor(horizon/4) rounds. Normalized cumulative-curve AUC is the sum of the cumulative curve divided by horizon squared. These curve summaries weight early outcomes more heavily and remain secondary.

`model_step_diagnostics.csv` preserves model index, hidden width, learning rate, all-round mean and maximum actual selected-action parameter-step Euclidean norm, and the fraction of rounds whose norm exceeds one. Values must match the checkpoint's complete accumulators. These are finite realized parameter changes, not local Taylor approximations, function-space changes, or gradient variances. Model width and parameterization affect the norm; average within a seed before any across-seed statistical analysis. Do not treat models or rounds as independent seed replicates.

Online output saturation uses probabilities **below 1e-6 or above 1−1e-6**. Replay/probe saturation computed at **.01/.99** is a different measure; percentages cannot be compared without recalculation at matching thresholds. Brier excess is squared prediction error relative to evaluator conditional means, not a calibration certificate. Snapshot diagnostic means equally weight saved pre-update observations.

The current-bank approximation/coverage gap is about the greedy actions represented by the bank at the sampled context; it is not irreducible architecture approximation error. IPS second moments concern scalar update weights, not gradient variance. The separate initial-step geometry probe describes local linearized sensitivity and must not be presented as observed finite online update behavior.

## Invocation

After all development runs are complete:

```powershell
uv run --frozen python scripts/analyze_v3_study.py --input runs/development_v3 --output artifacts/development_v3_analysis --mode development --baseline v2_marginal --plan artifacts/v3_development_plan.json --source-snapshot artifacts/v3_source_snapshot
```

Only after selection and the final plan are frozen, and the complete final matrix has run:

```powershell
uv run --frozen python scripts/analyze_v3_study.py --input runs/confirmation_v3 --output artifacts/confirmation_v3_analysis --mode final --baseline v2_marginal --selection artifacts/development_v3_analysis/selection.json --plan artifacts/v3_confirmation_plan.json --source-snapshot artifacts/v3_source_snapshot
```

Final candidate identity is read from the selection; `--primary-candidate` can explicitly repeat it but cannot replace it. Actual final directory/plan names may differ; pass their frozen paths. `--mode smoke` permits a smaller engineering cohort, still requiring the declared ten-method matrix and matching plan/snapshot. Smoke emits no selection or primary claim. Outputs must use a fresh directory.

Retain unfavorable results, the original V2 findings, all development candidates, and the final controls. Keep 4000-series seeds reserved for the future main study. Do not inspect 6000-series data before this iteration's final design is frozen, and do not enlarge its final cohort based on outcomes.

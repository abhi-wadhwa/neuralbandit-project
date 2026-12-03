# V5: finite-grid committee efficiency study

This design is declared before accessing development seeds 9000–9004 or confirmation seeds 9100–9109. It changes only existing supported configurations. Scientific source, dependency locks, older studies and their frozen analyses remain unchanged.

## Question and scope

Can a smaller unweighted committee improve the full 15-member UNW method's regret while reducing its parameter and member counts? This is a finite-grid empirical efficiency modification, not a new contextual-bandit principle. We retain the full committee and a single-model control, and preserve negative results. Removing members also changes initialization draws, sampling and subsequent feedback; the contrast estimates total algorithm effects, not the isolated causal effect of removing fixed trained members.

The four tasks cross stationary/irregular streams with nonlinear scale 1/4. Context dimension is 20 and there are seven actions. The existing generator multiplies that scale by .25 in even regimes and 1 in odd regimes; the “high” task therefore does not imply one constant nonlinearity over all drift regimes. Irregular dwell times remain 4,000–7,000 rounds. Methods within a seed/task share potential-outcome worlds.

## Development fixed before outcomes

Five seeds (9000–9004), four tasks, four methods and a 10,000-round horizon give **80 runs / 800,000 rounds**. Neural methods use MSE, no trainable biases, plain SGD, epsilon .05, gamma .1, selected-model EXP3 and unweighted reward-model updates. They differ only in the declared bank, although initialization and ensuing histories consequently differ.

| Method | Widths | Rates | Members | Trainable reward parameters |
|---|---|---|---:|---:|
| Full UNW anchor | 1,5,25,50,100 | .001,.010000000000000002,.1 | 15 | 79,821 |
| Three-width candidate | 5,25,100 | .01 | 3 | 19,110 |
| Three-rate candidate | 25 | .001,.01,.1 | 3 | 11,025 |
| Single-model control/candidate | 25 | .01 | 1 | 3,675 |

Width 25/rate .01 is the earlier declared representative; the three-width grid spans small, middle and wide networks. The three-rate grid preserves rate diversity at the representative width. The full anchor retains its original floating-point middle-rate literal. We do not claim identical initial parameter subarrays between the banks. Counts include independent input/output reward weights across actions and members, excluding selector state, nontrainable zero bias arrays and transient buffers.

Selection minimizes final regret per round, averaging seeds within each task and then tasks equally. Only exact equal-score ties are broken by fewer trainable parameters, then lexicographic method label. Runtime does not enter selection. A candidate qualifies only if it strictly improves the anchor score. If no candidate qualifies, report negative development and stop: no expanded grid, extra seeds, or confirmation.

## Confirmation predeclared before development outcomes

If a candidate qualifies, freeze its configuration and selection provenance before accessing seeds 9100–9109. Compare selected candidate, full15 UNW, matched conditional-update NB2 and LinUCB across the same four tasks at **20,000 rounds**, for **160 runs / 3.2 million rounds**. The longer confirmation horizon tests transfer to the manuscript's horizon; it is not a post-outcome change. Total maximum cost is **240 runs / 4 million rounds**, with one worker.

Matched NB2 retains the full bank, epsilon .05 and .001/.01/.1 rates, changing reward weighting to the original conditional interpretation. It is not the historical source-parameter experiment. LinUCB uses a disjoint intercept model, regularization one and alpha one; its exploration policy differs from fixed epsilon-greedy.

The primary endpoint is the full15-UNW-minus-selected difference in each seed's equal-task mean cumulative expected pseudo-regret. There are ten independent seed clusters, each containing four dependent task outcomes. Use 10,000 whole-seed bootstrap resamples with seed 1729 and a percentile 95% interval. The support rule requires a positive mean, interval entirely above zero and two-sided exact sign p below .05. The sign test addresses sign balance, not the mean-null hypothesis.

The secondary regret family contains fourteen comparisons: four task-specific selected-versus-full15 contrasts, plus selected versus each of matched NB2 and LinUCB for the aggregate and each of four tasks. Holm adjusts those fourteen sign-test p-values; their bootstrap intervals remain unadjusted. No task becomes the primary after outcomes. Development is not pooled with confirmation.

Realized reward, learning curves, prediction MSE to conditional means, extreme output saturation, member counts, parameter counts and elapsed seconds are descriptive. Shared-host timing includes diagnostics and competing work; it is not an isolated speed benchmark. Exact parameter reductions are not equivalent to measured resident-memory reductions. LinUCB's listed parameter count includes reward coefficients but not covariance state.

## Information boundary and integrity

Only contexts and chosen-action scalar rewards enter the learner. Hidden means, unchosen rewards and drift schedules remain evaluator-only. No replay, new optimizer, reward clipping, stopping rule or source modification is introduced. The analyzer checks the full declared run matrix, source/configuration identities, checkpoint completion and bounded traces, summary agreement, and paired world hashes.

`scripts/optimize_v5_committee.py` owns freeze/run/analysis. Plans record its hash, the unchanged helper hash, resolved configurations and selection provenance. The development selection and raw evidence hashes are verified before the confirmation freeze. Existing plans/results refuse overwrite. Any implementation correction after freezing must be documented as such; it must not silently change the experiment.

```powershell
uv run --frozen python scripts/optimize_v5_committee.py freeze-development
uv run --frozen python scripts/optimize_v5_committee.py run-development
uv run --frozen python scripts/optimize_v5_committee.py analyze-development
# Continue only when the fixed selection is eligible:
uv run --frozen python scripts/optimize_v5_committee.py freeze-confirmation
uv run --frozen python scripts/optimize_v5_committee.py run-confirmation
uv run --frozen python scripts/optimize_v5_committee.py analyze-confirmation
```

For a released already-frozen study, omit the freeze commands. Use `--input` and `--output` for separate reproduction directories and retain the recorded scientific settings. Reproduced observations are not new independent confirmation. No claim of better performance is made by this plan; completed results determine the conclusion.

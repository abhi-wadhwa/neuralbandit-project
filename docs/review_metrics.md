# Critical review of existing metrics

This is an exploratory audit of 66 completed runs in `runs/final`: the 12 synthetic pilot runs, six CoverType pilot runs, and 48 short pipeline evaluation runs. It does not revise historical experiments or certify an improved method. The reusable script reads trusted local checkpoints and validates their identities, counters, and change windows against the summaries. It never changes learner code or its recorded source identity.

```powershell
uv run --frozen python scripts/review_existing_metrics.py --output artifacts/methodology_review
```

The output directory must be new. To audit another complete sweep, repeat `--input PATH`. Checkpoints contain Python pickle; only use locally generated trusted artifacts. Outputs include JSON provenance, CSVs, two figures, and checksums. The script hash is recorded separately from the original learner code hash.

## What the existing evidence says

The short tuning workflow selected half-life 250. Its mean tuning reward was 0.482667, compared with 0.480867 at half-life 1,000 and 0.476333 without forgetting. Selection over this small grid and three tuning seeds is noisy. The selection is not the full proposed tuning study.

For the selected discounted method versus original NB2, on the three pipeline evaluation seeds:

| Environment | Mean reward-rate difference | Wins / seeds | Exact two-sided sign p | Mean paired post-change regret-rate difference |
|---|---:|---:|---:|---:|
| Stationary | -2.353 percentage points | 0 / 3 | 0.25 | Not applicable |
| Abrupt | -1.570 percentage points | 1 / 3 | 1.00 | +0.006265 |
| Gradual | -1.583 percentage points | 0 / 3 | 0.25 | +0.005710 |
| Irregular | -1.453 percentage points | 0 / 3 | 0.25 | +0.008005 |

Positive regret differences are unfavorable. These results do not support a gain from this selected setting. The original synthetic pilot used a different setting and showed a positive but uncertain reward difference. Both findings belong in the record; combining them into a single mean would obscure their different horizons, settings, and seed roles.

The irregular seed-level reward-rate differences are all negative, but only three seeds were run. A percentile bootstrap can exclude zero in this situation while the exact two-sided sign test remains at 0.25. Neither method makes three seeds adequate for a research claim. The sign test is a sensitivity check, not a replacement primary endpoint or an excuse to choose whichever statistical test looks favorable.

The stationary cost matters: the discounted method's worst observed reward rate is 45.97%, versus original NB2's 49.52%. In irregular drift the corresponding minima are 49.05% and 50.67%. These minima may come from different seeds; paired differences remain the correct method comparison. Three seeds cannot estimate a population tail or support a CVaR/robustness claim.

CoverType's two-seed pilot gives discounted NB2 47.41%, original NB2 43.03%, and LinUCB 56.15% mean reward. The two positive discounted-original seed differences produce sign p=0.50. This is a useful pipeline check, not superiority over strong baselines.

## Selector concentration and available mechanism evidence

At half-life 250, the mean effective model count `exp(H(p))` is approximately 14.63–14.66 out of 15 across pipeline environments. Original NB2 averages approximately 9.98–11.51. These sparse observations are consistent with aggressive discounting retaining little selector concentration. They motivate testing the strength of forgetting; they do not prove the cause of the performance gap.

The audit reports entropy, `exp(entropy)`, inverse Simpson count `1/sum(p^2)`, and maximum model probability at each saved diagnostic timestamp. Summaries first average samples within each run, then summarize seeds. They are equal-sample averages, including the final diagnostic sample, rather than time-weighted estimates.

`metrics.csv` stores the most recent sampled entropy. Typically, the value on the completed-round 1,000 row comes from pre-update round zero, and the next row uses round 1,000. It must not be treated as contemporaneous entropy. This audit instead uses `diagnostics.npz`, whose round indices explicitly identify pre-update observations. Future logging should carry the source timestamp or recompute at the recorded metric time.

The available greedy-score gap is

`max_m s_m(x_t) - sum_m p_m(t) s_m(x_t)`,

where each score is the evaluator's expected reward for that current network's greedy action on one sampled context. This is a gap within the current bank along one learner's trajectory. It excludes action exploration, does not compare against the optimal action outside the bank, and does not predict the gain from training another policy. Different learners have different bank parameters, so their gaps cannot isolate a causal selection effect. In fact, the discounted method can have a smaller sampled bank gap while achieving worse cumulative reward.

The logs contain probabilities and greedy expected rewards at roughly 1,000-round intervals. They do not contain per-model action identities or prediction vectors. Distinct actions can have equal scores, and identical scores do not imply agreement. Therefore true action disagreement, expert ranking stability between adjacent rounds, predictive calibration, uncertainty quality, and an all-actions oracle gap cannot be recovered. The default traces also omit selected action propensities, preventing valid IPS/DR reconstruction. Do not infer these metrics from the score standard deviation, which is reported only as score dispersion.

## Adaptation and censoring

All 156 recorded change events in this audit are marked recovery-inapplicable. These synthetic regimes change teacher parameters and may change difficulty; reaching the previous regime's reward level is not a well-defined recovery target. Inapplicable events are not censored failures. A zero eligible-event denominator must remain unavailable.

Post-change regret is available exactly from checkpoint arrays. Windows end at the next change, 5,000 rounds, or the run end, whichever comes first. The audit verifies the recorded windows and sums them within each seed before comparing algorithms. Post-change regret rate divides a seed's total window regret by its observed window rounds; events are not treated as independent replicates.

The audit also reports post-minus-pre regret-rate differences using a pre-window that cannot cross the preceding change. This is a descriptive excess-regret measure, not a causal adaptation penalty: a harder new regime can increase regret even for an otherwise unchanged policy. Gradual changes have no single clean transition boundary. The paired method contrast on the same generated stream is more interpretable than a claim based on excess regret alone.

For future equal-difficulty abrupt studies, preregister the recovery threshold, minimum dwell time, confirmation window, and censoring rule. Report eligible, observed, and censored counts with recovery curves when sample size supports them. Do not replace censored times with the horizon or average only recovered events without that qualification.

## Improved analysis rules

- Keep final paired reward as the declared primary endpoint. Report paired expected-regret differences as a secondary endpoint because they remove realized reward noise while using evaluator-only knowledge.
- Include every seed's effect, its mean, sample dispersion, wins/ties/losses, and worst observed result. Keep environment, horizon, experiment, regret definition, and tuning setting separate.
- Treat stationary degradation as a cost of adaptation. A tolerance for noninferiority must be declared before examining new results; it cannot be invented to fit this pilot.
- Use uniform selection, selector reset, fixed-network baselines, and strong nonstationary baselines to distinguish selector adaptation from network learning and exploration. Compare paired seeds; retain unfavorable outcomes.
- Log model action identities, evaluator-only expected action rewards, model probabilities, and a sparse prediction matrix at matched timestamps when a mechanism claim needs them. Check that logging does not mutate learner state or RNG. Avoid equating neural score spread with calibrated uncertainty.
- State runtime scope. Existing throughput includes online execution, diagnostics, and checkpoint writes but excludes model/environment construction and initial data preparation. Small concurrent runs are noisy measurements, not a universal speed benchmark.
- Use fresh seeds after redesign. Seeds 100–102 have already informed this review and are now development evidence. Lock new evaluation seeds, settings, and decision rules before the next final comparison. Do not quietly relabel the old seeds as unseen.

The generated bootstrap intervals remain explicitly exploratory. With two or three seeds, there is no reliable empirical estimate of uncertainty or rare failure risk. Additional seeds and longer, varied regimes are needed before claiming better learning, robustness, or practical relevance.

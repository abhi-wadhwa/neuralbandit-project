# Critical environment and experimental-design review

December 2, 2026. This review separates observed measurements from proposed experiments. It does not establish an improvement. No implementation source was changed for this audit, and no learner received oracle information.

## Findings that affect conclusions

1. **The current final-evaluation seed list is no longer entirely untouched.** `configs/evaluation.yaml` uses 100–109, whereas the completed and inspected pipeline evaluation already used 100–102. Those seeds share initial latent functions, contexts, rewards, and learner initialization with longer runs. Extending the horizon does not erase this exposure. The new mechanism study uses development seeds 2000–2009. Reserve 3000–3029 for a future locked main evaluation; do not inspect their world statistics while choosing the method.
2. **A change in the optimal action is not evidence of a change in the best committee member.** All members learn online on shared chosen-action feedback. A large environment shift can hurt every member similarly. Existing logs contain only 11 single-context expert scores per 10,000-round pipeline run; these cannot establish persistent expert-ranking changes. The mechanism linking selector forgetting to better performance remains unverified.
3. **Parameter drift changes both the reward function and its difficulty.** The implementation redraws all coefficients and biases, and alternates nonlinear scale between 0.25 and 1.0 under the resolved default configuration. Raw reward changes or recovery to the previous reward rate therefore conflate adaptation with oracle changes. Use dynamic pseudo-regret, fixed post-change windows, and explicit oracle levels. Do not interpret recovery to an old raw reward level for parameter drift.
4. **Label permutation has matched difficulty but predominantly near-linear structure.** It retains regime-zero parameters and its low nonlinear scale, then rotates action coordinates. This is useful as a remapping/forgetting stress test. It does not test whether a larger neural architecture handles alternating complexity. Its action permutation is also highly structured and periodic, unlike a general real deployment shift.
5. **Timescale transfer is currently confounded with method quality.** Pipeline tuning used horizon 5,000 / interval 1,000; evaluation used 10,000 / 2,500. Full tuning specifies 100,000 / 20,000; full evaluation 200,000 / 40,000. A selected absolute half-life changes its fraction of a regime. This is an acceptable transfer challenge only if declared; it is not matched tuning/evaluation. Full tuning includes only synthetic environments but its selected configurations are also applied to CoverType. Call that cross-domain transfer or add separate development-only CoverType tuning.
6. **The small pilot does not support a strong positive or negative population claim.** Three paired seeds give very weak uncertainty estimates even with thousands of bootstrap draws. Millions of rounds do not provide millions of independent replicates. Whole seeds are the units; environment families sharing seeds are correlated. Ten seeds support diagnostic estimates, while sample size for a final smallest-effect claim should be fixed using development variability before accessing the reserved final seeds.
7. **CoverType imbalance matters.** Across the raw 581,012 examples, the largest class has 283,301 examples (48.76%). The class counts are `[211840, 283301, 35754, 2747, 9493, 17367, 20510]`. Uniform chance is 14.29%, but an informed constant-class policy can be much stronger. A short discounted pilot reward rate of 47.41% is not persuasive simply because it beats uniform chance. This full-data majority is a descriptive oracle, not a deployable baseline fitted to evaluation labels; fit any actual constant-class baseline on calibration labels or online feedback only. After cyclic relabeling, a static action and an oracle rotating-majority policy are different comparators.
8. **The implemented synthetic `bernoulli_linear` world has logistic mean reward.** Its logits are linear; its conditional rewards are sigmoid(linear), not exactly linear in context. It is useful as a simple control, but should not be described as satisfying the exact linear-reward assumptions of LinUCB. Current extension LinUCB/D-LinUCB configurations include intercepts, fixing the earlier avoidable omission. Fixed alpha=1 is a disclosed diagnostic baseline, not evidence of comparison against a well-tuned strong baseline.

## Executed independent environment measurements

The reproducible script is [audit.py](../artifacts/methodology_environment/audit.py). Run from the project root:

```powershell
.venv/Scripts/python.exe artifacts/methodology_environment/audit.py
```

The audit used fresh development seeds 1000–1009, 20,000 stream rounds, 20 dimensions, seven actions, and nonlinear scale 1.0. Abrupt regimes have length 5,000. For each world, 16,384 independent uniform contexts (separate RNG namespace 881) were reused across regimes to isolate function changes from context sampling. These seeds are now exposed development seeds. The independently implemented reward evaluator was checked against stored environment probabilities at 32 rounds per regime, to absolute tolerance 1e-14.

A linear approximation diagnostic fits all seven **true expected reward functions** by ordinary least squares with an intercept on 8,192 probes and evaluates on the other 8,192. This privileged diagnostic measures representational difficulty. It is neither a bandit algorithm nor an achievable finite-feedback performance estimate. Means below average the declared seeds and regimes; transitions within a seed are not independent replicates.

| World / regime | Oracle reward | Uniform reward | Best constant action | Linear diagnostic policy's oracle gap |
|---|---:|---:|---:|---:|
| Nonlinear parameter drift, even | 0.7101 | 0.4999 | 0.6025 | 0.00359 |
| Nonlinear parameter drift, odd | 0.7814 | 0.4997 | 0.5965 | 0.03636 |
| Nonlinear label permutation, any | 0.7038 | 0.4968 | 0.6039 | 0.00360 |
| Logistic-linear parameter drift, even | 0.7030 | 0.4999 | 0.6033 | 0.00009 |
| Logistic-linear parameter drift, odd | 0.7056 | 0.4996 | 0.6066 | 0.00011 |

The nonlinear parameter world's linear reward-prediction RMSE rises from 0.0302 in even regimes to 0.1065 in odd regimes. Thus it has a measurable complexity contrast, although the even regimes are close to linear for action choice. Mean most-common optimal-action share is 34.45% in even regimes versus 26.78% in odd regimes, so the worlds are not action-balanced. Across all audited world/regime combinations this share ranges from 18.40% to 55.40%. These are properties to disclose, not reasons to discard difficult seeds.

| Abrupt change type | Optimal-action switch on same contexts | Regret of pre-change oracle under new world | Mean absolute action reward change |
|---|---:|---:|---:|
| Nonlinear parameter replacement | 85.97% | 0.2579 | 0.2150 |
| Nonlinear cyclic label permutation | 100.00% | 0.2314 | 0.1709 |
| Logistic-linear parameter replacement | 85.41% | 0.1994 | 0.1722 |

These establish meaningful decision-level shifts. They do **not** establish exploitable expert-ranking shifts. Label permutation preserves the oracle reward exactly on shared contexts. Independent parameter replacement changes it, with average even/odd oracle difference 0.0712 per round. For 20,000 actual stream contexts, mean oracle levels are stationary 0.7037, abrupt 0.7458, gradual 0.7386, and irregular 0.7423. Gradual interpolation partially reduces oracle separation during transitions; comparing raw rewards across these families is not a controlled difficulty comparison. Irregular streams in this audit have three or four changes; per-seed post-change statistics should weight seeds equally and disclose event counts.

Machine-readable rows: [regimes.csv](../artifacts/methodology_environment/regimes.csv), [transitions.csv](../artifacts/methodology_environment/transitions.csv), [streams.csv](../artifacts/methodology_environment/streams.csv). The [manifest](../artifacts/methodology_environment/manifest.json) records source, script, output, and historical input hashes and dependency versions.

## What the old selector logs show

Across the 48 completed held-out pipeline runs, mean snapshot selector entropy is 2.6840 for discounted h250, versus 2.3594 for original NB2 and the uniform maximum ln(15)=2.7081. Mean maximum model probability is 0.0960 for discounted versus 0.2038 for original (uniform: 0.0667). In the initial h1000 pilot, discounted entropy is 2.5988 and maximum probability 0.1343. Short forgetting leaves the selector close to uniform in these runs. This is consistent with loss of useful specialization; it does not by itself identify the cause of worse rewards. The record is [historical_diagnostics.csv](../artifacts/methodology_environment/historical_diagnostics.csv); the existing source-hashed summaries remain authoritative for performance.

The pilot evaluation already shows negative discounted-minus-original reward differences in every family. Neither the favorable first pilot nor the later negative pilot should be selected as the sole conclusion. Present both chronologically identified exploratory studies and make the next hypothesis explicit before running it.

## Fixed next diagnostic plan

The parent experiment plan declared the following before new learner results: 20,000 rounds, seeds 2000–2009, three synthetic settings (stationary parameter world, irregular parameter drift with dwell 4,000–7,000, and abrupt label permutation at 7,000 / 14,000), and eight variants: original, discounted h1000, uniform, marginal-propensity only, shared-action selector feedback only, both changes, both plus h1000, and fixed-alpha LinUCB. This gives 240 runs / 4.8 million rounds. Treat this as a mechanism study; it is not the final untouched confirmation. Identical committee, learning rates, action exploration, environment seeds, and potential outcomes across neural variants are required.

Declare one primary paired comparison: both changes versus original, with equal-weight aggregation across the three named settings, and separately report all per-setting results. The factorial four-cell contrast (original / marginal only / shared only / both) tests attribution; discounted and uniform controls test whether any gain is simply altered selection concentration. Reward, pseudo-regret, post-change regret windows, wall time, and model-selection concentration must all remain visible. Do not discard stationary harm or the label-permutation failure mode after observing outcomes. Fixed LinUCB alpha does not settle tuned baseline superiority.

Additional diagnostics to preregister before another instrumented run:

- Freeze 2,048 independent probe contexts per world, excluded from training. At initialization and every 1,000 rounds, evaluate each model's greedy expected reward on that probe set. No probe reward or ranking may enter learning or model selection.
- At each change, hold the committee parameters fixed and score exactly the same models and contexts under old and new reward functions. Record Spearman rank correlation, top-model identity change, maximum-minus-median expert quality, selector-weighted quality, uniform-mixture quality, and best-model minus selector-mixture gap. This isolates environmental ranking shifts from online adaptation. Also record post-change snapshots at +1,000 and +3,000 rounds.
- For gradual drift, distinguish first transition round, transition midpoint, and fully changed regime. Compare fixed-length post-change pseudo-regret within each setting, stopping at the next change; do not compare unmatched window lengths without rates and counts.
- For repeated experiments, report the seed-wise factorial interaction and paired differences with uncertainty, not a collection of unpaired per-method error bars. Select one primary test and label secondary analyses exploratory; a bootstrap interval from three seeds is not a reliable confirmatory significance rule.

The saved final checkpoints can support a retrospective fixed-model probe audit, but cannot reconstruct models immediately before past changes. Such an audit must be labeled post hoc and cannot replace the preregistered time-series probe study.

## Manageable real-data follow-up and final confirmation

After the mechanism study, a separate exploratory CoverType follow-up can use seeds 2010–2019, 20,000 rounds, stationary and abrupt cyclic relabeling at 7,000 / 14,000, and original / combined / intercept LinUCB: 60 runs / 1.2 million rounds. Keep settings fixed, use the already disjoint calibration fit, and publish all outcomes. Call it a follow-up selected after synthetic diagnostics. The shared shuffled CoverType corpus means seed replicates quantify stream/order/learner randomness, not uncertainty across independent real-world datasets; two synthetic shifts on one dataset do not establish broad real-world robustness.

Before final confirmation, freeze the method, candidate search, tuning environments, horizon/dwell distributions, metric definitions, seed sample size, primary contrast, acceptable stationary-performance loss, and full analysis script. Reserve seeds 3000–3029, with any eventual smaller sample size chosen using development-only variance and a stated smallest meaningful effect. Tune every advertised strong baseline under a comparable disclosed budget; retain source-default replication as its own track. If evaluation deliberately changes timescale or domain, include matched-condition results and name the transfer condition. Record the entire candidate and seed ledger to prevent revisiting inspected seeds as unseen evidence.

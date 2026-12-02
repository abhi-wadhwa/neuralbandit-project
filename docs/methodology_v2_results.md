# Executed methodology studies

**Final status:** 580 research runs / 11.6 million online rounds completed across three distinct cohorts; 129 software/analysis tests pass. The locked final cohort supports lower regret for the combined estimator at selected exploration/rate settings versus a matched original algorithm. It does not establish shared feedback's added value or superiority over LinUCB. All experiment work stopped after the prespecified final cohort.

At the original settings, the combined estimator changes improved prediction diagnostics but **did not establish the prespecified primary performance benefit**. The simpler LinUCB benchmark remained substantially stronger. This motivated matched exploration/step-size controls and a separate locked confirmation cohort; the stages must not be pooled or relabeled after seeing their results.

## Fixed mechanism study

Executed 240 runs / 4.8 million rounds: eight methods, three worlds, ten fresh paired seeds (2000–2009), 20,000 rounds each. The source and plan were frozen before launch in commit `e18ccfe`; scientific source hash is `b9ef631e88bdc6aad8d9ee11a2bd14c679b540ac797dd36ffc3e416ab17ebbcd`. The complete matrix passed artifact/pairing validation.

Mean cumulative expected pseudo-regret, lower is better:

| Method | Stationary | Irregular drift | Label permutation |
|---|---:|---:|---:|
| Original NB2 | 3120.7 | 4372.2 | 3741.7 |
| Discounted NB2, h=1000 | 3488.3 | 4484.6 | 3925.8 |
| Uniform committee | 3800.8 | 4848.0 | 4143.0 |
| Marginal weighting only | 2688.1 | 4193.4 | 3422.0 |
| Shared feedback only | 2939.3 | 4284.2 | 3773.5 |
| Marginal + shared | 2668.0 | 4226.4 | 3408.9 |
| Marginal uniform committee | 3656.4 | 4517.5 | 3918.7 |
| LinUCB, fixed alpha=1 | **645.4** | **2948.8** | **2756.7** |

The locked primary comparison was combined versus original on irregular drift. Mean regret reduction was **145.83 (3.34%)**, with paired 95% bootstrap interval **[-3.72, 345.91]**. There were **6 wins and 4 losses**; exact two-sided sign p=.7539. Median improvement was only 38.48, smaller than the mean. This does not establish a reliable improvement. The bootstrap interval describes the mean effect; the sign test addresses sign balance, so they are not interchangeable tests.

On irregular drift, combined was **33.02 regret worse than marginal alone**, with interval [-183.05, 104.95] for its benefit and five wins/five losses. Shared feedback's incremental value is unestablished. Combined beat marginal-uniform by 291.12 regret on average, suggesting the learned selector still matters, but that secondary contrast is exploratory. Stationary and permutation combined improvements of 14.51% and 8.89% are also secondary; the 59-test Holm family is underpowered with ten sign-test pairs.

## What the diagnostics explain

- On irregular drift, selector-weighted saturation fell from **59.82%** for original to **34.96%** for marginal alone and **37.03%** for combined. Unweighted values were 61.87%, 40.17%, and 43.37%. These average probability extremes across models/actions and saved contexts, not the fraction of played actions predicted incorrectly.
- The actual maximum neural importance weight remained **1400**. Marginalization reduces concentration when experts recommend different actions; it cannot remove the exploration floor for an action none recommends.
- Combined took about **1.44× original elapsed time** on irregular drift; marginal alone about **1.32×**. The all-model forward pass has a real cost. Timings come from concurrent local runs and are approximate profiles, not isolated hardware benchmarks.
- Recovery fraction can be misleading: LinUCB had 16/20 permutation events censored despite lowest overall regret, because its own pre-change return target was higher. Original recovered in 13/20 events versus 11/20 for marginal and combined. Do not rank methods by recovery fraction alone.
- The large per-context expert opportunity gap is not all actionable global-selector regret. A post-hoc decomposition over 210 neural runs and 581 regime segments found that roughly 65–80% of this opportunity even within regimes reflected flexibility of the context/time-varying expert benchmark rather than the gap to one fixed expert. Banks evolve on their own trajectories; this does not prove a contextual gating network would help.

The evaluator's gap identity was independently recomputed from predictions and true means across all 210 neural runs, with maximum numerical discrepancy below 6e-16. Primary differences/intervals were independently reproduced, and report/source hashes and figures were checked.

## Exploratory exploration/step-size sensitivity

Executed another 180 runs / 3.6 million rounds on seeds 2010–2019, including eight factorial cells and matched LinUCB. Both methods received the same settings; the rates were scaled together without changing committee widths or initialization.

| Exploration | Rate multiplier | Irregular regret: original → combined | Stationary regret: original → combined |
|---|---|---:|---:|
| .005 | 1 | 4413.5 → 4363.1 | 3466.2 → 3255.1 |
| .005 | .1 | 4547.1 → 4387.0 | 3536.8 → 3183.5 |
| .05 | 1 | 4174.5 → 3914.2 | 3223.9 → 2529.0 |
| .05 | .1 | 4175.8 → 3778.0 | 3126.8 → 2500.0 |

At .05 exploration / .1 rate multiplier, the combined benefit was 397.80 regret on irregular drift, interval [306.95, 533.81], and 626.80 on stationary streams, interval [576.49, 680.52], with ten wins in both environments. The 40-comparison Holm-adjusted sign p was .078125. These are promising exploratory effects, not independent confirmation of a configuration chosen from this grid.

Within original NB2, raising exploration alone helped by about 239 irregular-regret units; lowering rates alone worsened regret by about 134. Thus “smaller steps fix the problem” is unsupported. The combination with greater exploration and lower-variance updates needs to be assessed as an interaction. The uniform exploration component supplies an expected `epsilon*T/K` observations per action: roughly 14 at epsilon .005 versus 143 at .05 over 20,000 rounds, before additional greedy selections.

At the selected .05/.1 setting, irregular selector-weighted saturation was 10.04% for matched original versus 2.35% for combined (unweighted 11.29% versus 7.73%). Combined runtime was about 1.39× original. LinUCB still had much lower regret: 2896.0 irregular and 604.5 stationary. The [full sensitivity report](../artifacts/sensitivity_v2_analysis/review.md) retains every setting, matched contrast, interaction, figure, and analysis limit.

The .05/.1 setting was then selected for the separately [locked confirmation](confirmation_v2_plan.md), with 20 unused seeds and marginal-only included to assess shared feedback's added value. It is not valid to call the grid's best observed setting a held-out winner.

## Independent short-horizon confirmation

The selected exploration .05 and learning-rate multiplier .1 were frozen before executing seeds 3000–3019. Original, marginal-only, and combined methods received the **same** settings, widths, initialization, and streams. Fixed-alpha-one LinUCB was retained. This is an algorithm comparison at the selected settings, not a comparison against the paper's untouched hyperparameters.

Executed 160 runs / 3.2 million rounds: four methods, two environments, 20 paired seeds, 20,000 rounds each. Source and analyzer hashes matched the locked [confirmation plan](confirmation_v2_plan.md), committed as `0ecc818` before launch. No additional seeds, parameter changes, or outcome-dependent stopping were used.

| Mean cumulative pseudo-regret | Matched original | Marginal only | Marginal + shared | LinUCB |
|---|---:|---:|---:|---:|
| Irregular drift | 4088.13 | 3765.72 | 3721.61 | **2897.48** |
| Stationary | 2659.93 | 2353.61 | 2284.98 | **658.08** |

The prespecified primary combined improvement on irregular drift was **366.52 regret units (8.97%)**, paired 95% bootstrap interval **[265.67, 463.59]**, **18 wins / 2 losses**, exact two-sided sign p=**.00040245**. This meets the plan's support criterion on the declared short synthetic protocol. It does not establish long-horizon, real-data, or state-of-the-art superiority.

The stationary combined improvement was **374.96 (14.10%)**, interval [262.08, 490.55], 20/20 wins; secondary Holm p=.00002861. Marginal-only also improved after correction: irregular benefit **322.41 (7.89%)**, interval [193.19, 447.56], 18/20 wins, Holm p=.00241470; stationary benefit **306.32 (11.52%)**, interval [204.34, 411.76], 19/20 wins, Holm p=.00036049.

Shared feedback's incremental value remains uncertain. Combined versus marginal-only gained **44.11** irregular-regret units, interval **[-31.82, 119.69]**, 11/20 wins, Holm p=1.0. The stationary increment was 68.63, interval [4.89, 128.71], 15/20 wins, Holm p=.16556. Do not present shared feedback as an independently established contribution, or treat nonsignificance as equivalence between the two methods.

Irregular selector-weighted saturation was **9.00% original, 3.26% marginal-only, and 2.08% combined**. Combined elapsed time was **1.44× original** on irregular and **1.47×** on stationary streams; marginal-only was about **1.30×/1.32×**. Thus the improvement costs computation. LinUCB remains substantially stronger and faster, despite its fixed untuned alpha.

The unchanged locked analyzer produced [the confirmation report](../artifacts/confirmation_v2_analysis/review.md), with exactly **20 pairs and 15 secondary tests**. Its generic warning about ten-seed/59-test power refers to the earlier mechanism study and does not apply to this cohort; the actual pair counts, family size, and p-values were independently verified. All six key paired contrasts were rederived directly from run summaries, agreeing to numerical precision, and every figure/source/artifact hash was checked.

## Recommendation

Retain **marginal-action weighting as the core supported improvement**. It improves both confirmed settings after correction and costs less than combined feedback. Retain combined feedback as a supported primary candidate, but keep its additional complexity optional until its incremental contribution is demonstrated. The marginal method is an economical choice, not a proven best or equivalent substitute.

Do not promote forgetting alone as the contribution: the initial negative result stays in the evidence. Do not claim the neural method beats strong contextual baselines: LinUCB still dominates here. The next research priorities are real-data confirmation, stronger tuned neural/nonstationary baselines, fair hidden-bias initialization controls, and longer horizons. The current final cohort is complete; those are future studies, not undisclosed extensions of this result.

## Read the full evidence

- [Detailed 240-run review](../artifacts/methodology_v2_analysis/review.md), including paired endpoints, seed effects, learning curves, interactions, and metric limits.
- [Per-seed metrics](../artifacts/methodology_v2_analysis/per_seed.csv) and [learning-rate diagnostics](../artifacts/methodology_v2_analysis/learning_rate_metrics.csv).
- [Expert comparator correction](../artifacts/methodology_expert_coverage/README.md).
- [Standard report](../artifacts/methodology_v2_standard/results.md) and [prospective plan](methodology_v2_plan.md).
- [Critical methodology review](methodology_review.md), including baseline fairness, seed contamination, and the no-hidden-bias expressivity restriction.

The source replication, short synthetic diagnostics, and subsequent exploratory sensitivity study are separate evidence. No result here is a final-paper reproduction, novelty certificate, or proof of general superiority.

# Locked version-3 confirmation

Frozen after the full 200-run development matrix, before accessing any 6000-range run. The predeclared rule selected **unweighted_mse** with mean regret rate 0.121532074, compared with v2_marginal at 0.155567828. These scores are exploratory selection evidence.

Evaluate exactly 160 runs / 3,200,000 rounds: seeds 6000–6019, stationary and irregular environments, 20,000 rounds, methods linucb, normalized_mse, unweighted_mse, v2_marginal. All scientific settings, rewards, architectures, and hyperparameters remain those of the development cells. No tuning, extra seeds, or optional stopping. Seeds 4000–4009 remain reserved.

Primary: v2_marginal-minus-unweighted_mse final cumulative expected pseudo-regret on synthetic_irregular. Positive means the selected method improves. Use the frozen analyzer's 10,000 paired whole-seed bootstrap resamples, 95% percentile interval, and two-sided exact sign test (zero differences excluded). Support requires mean >0, interval entirely >0, and sign p<.05. The bootstrap concerns a mean; the sign test concerns the probability of improvement, so they are distinct checks.

Secondary family: final regret for the following directed control-minus-method pairs in each environment, excluding the one primary comparison: [('linucb', 'unweighted_mse'), ('normalized_mse', 'unweighted_mse'), ('v2_marginal', 'linucb'), ('v2_marginal', 'normalized_mse'), ('v2_marginal', 'unweighted_mse')]. There are **9** Holm-adjusted sign tests. Intervals are unadjusted marginal intervals, not simultaneous confidence intervals. Realized reward, learning curves, runtime, scoring error, saturation, and update norms are descriptive secondary metrics; no favorable diagnostic becomes a replacement primary endpoint.

The opposite-weighting cell controls loss/bias; normalized_mse controls the 1/K step-scale change. Identical method labels are deduplicated. The v2 anchor is marginal weighting with selected-model feedback, not original conditional-weighted NB2. Results must retain LinUCB even if it wins. Do not pool development and final cohorts. Stop after this cohort regardless of outcome. This is a short synthetic follow-up, not a theorem, real-data result, or complete source-paper reproduction.

The JSON freeze records exact source, resolved configuration, development selection, analyzer/helper, and analysis-protocol hashes. See [development plan](v3_development_plan.md) and [analysis protocol](v3_analysis_protocol.md).

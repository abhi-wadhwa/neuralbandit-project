# Exploration and learning-rate sensitivity

This is an exploratory follow-up to the 240-run mechanism study, not confirmation of a chosen winning configuration. Reviewers recommended these grid values before inspecting the mechanism-study outcomes; the complete follow-up design is frozen after those outcomes and before running this new cohort.

Use fresh seeds 2010–2019, 20,000 rounds, stationary and irregular parameter worlds with the same definitions as version 2. Cross original versus marginal+shared with epsilon {.005,.05} and learning-rate multiplier {1,.1}. Apply each multiplier to all three committee rates; preserve widths, parameter initialization, optimizer, model exploration, and selector learning rate. Add fixed-alpha-one LinUCB on the same streams as an external benchmark. Nine methods × two environments × ten seeds = 180 runs, 3.6 million rounds.

Primary purpose: determine whether changes in exploration or neural step size explain more of the source method's weakness than the proposed estimator changes. Compare original versus combined at each matched setting, and compare exploration/rate changes within original. Report paired effects, intervals, wins/ties/losses, factorial interactions, saturation, Brier excess, realized weight concentration, and runtime. Use whole seeds, retain all configurations and failures, and disclose the multiplicity family. Regret is the main descriptive endpoint; no output is automatically a confirmed final model.

Do not compare new methods on these seeds with old results from different seeds as if paired. Do not choose a promising setting here and report its same-cohort performance as unseen confirmation. Seeds 3000 and above remain reserved. The cohort does not add CoverType, long-horizon replication, or a modern neural baseline.

Unchanged source code is frozen by hash in `artifacts/sensitivity_v2_plan.json`, together with the complete resolved grid. The original 240-run study remains intact and its primary result is not relabeled based on this follow-up.

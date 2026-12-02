# Experiment protocol

**December 2 methodology amendment:** seeds 100–102 have been inspected. The separately frozen [mechanism plan](methodology_v2_plan.md) uses 2000–2009; [exploratory sensitivity](sensitivity_v2_plan.md) uses 2010–2019; [locked short confirmation](confirmation_v2_plan.md) uses 3000–3019. Future long-horizon main evaluation/ablation configs now reserve 4000–4009. This document's earlier forgetting-only plan remains historical context, not a prospective claim about these studies. See the [critical review](methodology_review.md).

This file defines the planned analysis before final evaluation. It is not a claim that any experiment has completed. The resolved run configs, frozen tuning selection, and artifact manifests govern the actual executed matrix; departures must be reported.

## Scientific scope

The main intervention changes the retention of EXP3 log weights in NeuralBandit2 while preserving the committee, action exploration, selected-action network training, and initialization. The research question is whether selection-layer forgetting helps when model usefulness changes, and when network relearning is the dominant adaptation limit.

The source method is [Allesiardo, Féraud, and Bouneffouf](https://arxiv.org/abs/1409.8191). The historical experiment must remain distinct from the extension evaluation. The [reproduction contract](reproduction_contract.md) records source ambiguities and implementation choices. Restarting has established prior art in [Besbes, Gur, and Zeevi](https://proceedings.neurips.cc/paper_files/paper/2014/file/91ba7292e5388b90b58d0b839a7f19ec-Paper.pdf); standard guarantees for independent bandit arms are not inherited automatically by co-trained neural configurations.

## Primary comparison

- Endpoint: final cumulative reward on the fixed irregular-drift synthetic family.
- Comparison: one globally selected discounted NeuralBandit2 versus original NeuralBandit2.
- Unit of replication: a whole seed/run.
- Pairing: identical contexts, potential rewards, environment parameters, and initial committee weights within each seed. Learner trajectories may diverge after actions differ.
- Effect: candidate reward minus original reward. Positive values favor discounting.
- Uncertainty: percentile interval from 10,000 paired bootstrap resamples of whole-seed differences, 95% confidence, analysis RNG seed 1729.
- At least 10 held-out evaluation seeds. One-seed outputs have no interval. Pilot outputs are not used to claim confirmed improvements.

Secondary comparisons include stationary, abrupt and gradual streams, CoverType, cumulative pseudo-regret, adaptation diagnostics, runtime, and committee/half-life ablations. They are exploratory unless separately declared before evaluation; no multiplicity-adjusted discovery claim is made by the report generator.

## Selection and seed separation

Tuning seeds are 10–12; final evaluation seeds are 100–109 unless a versioned config declares a change before the final run. Tuning may inspect all declared tuning environments. Final evaluation rewards, diagnostic scores, and hidden change schedules must not determine discount half-life or baseline hyperparameters.

The discount search includes retention half-lives 250, 1,000, 5,000, and 20,000 rounds plus no forgetting. Use a maximum of 12 candidate configurations per tunable method and the same three tuning seeds. Record actual trials and compute, including failures. Select one global half-life by mean reward per round, equally averaged across the declared tuning environments and seeds. This normalization assumes rewards lie in [0,1]. Freeze config hashes and all selected settings in `selection.json` before evaluation.

Periodic selector-reset intervals are chosen without knowing evaluation drift times. Compare original, discounted, reset, uniform selector, fixed configuration, LinUCB, and a published nonstationary contextual baseline. Include the full source-paper comparison only after audited implementations are available. Missing modern baselines limit the strength of any state-of-the-art claim.

## Metrics and comparability

The agent receives context and the chosen action's scalar reward only. Full reward vectors, conditional expected rewards, regime IDs, and change points are evaluator-owned.

Synthetic pseudo-regret uses the generator's expected reward of the best action minus that of the chosen action. CoverType perfect-label regret equals classification mistakes. Neither is interchangeable with a difference from the historical offline-classifier benchmark. Every table and plot labels the comparator.

Report exact final cumulative counters from summaries, not estimates reconstructed from downsampled plots. Time-course bands are one sample standard deviation across seeds; paired bootstrap intervals refer to final differences. Never treat time steps or event windows as independent replicates.

The report rejects mixed horizons, code hashes, or regret definitions within a track/environment comparison; it rejects differing data hashes within a paired seed. Reference and extension tracks may intentionally have different horizons. Algorithms must share seed sets for complete paired reports. Incomplete exploratory reports must opt in explicitly and disclose omissions.

## Post-change analyses

Use the first 5,000 rounds after each change, censored at the next change or run end if earlier. Report the actual number of rounds in each window. Aggregate post-change regret within each seed before estimating variability across seeds.

For equal-difficulty abrupt settings, define operational recovery using mean reward over the preceding 5,000 rounds. A post-change 1,000-round nonoverlapping window must reach that mean minus 0.02 for three consecutive windows. Recovery is timestamped at the end of the confirming third window; censor at the next change or run end. Report recovered fraction and censoring, rather than substituting the run horizon for censored recovery times. Do not apply this definition when changed regime difficulty invalidates the pre-change target.

Selector probability and current-bank greedy expected-reward diagnostics must use pre-update predictions and leave learner state/RNG untouched. Current-bank scores along one learner's trajectory are not counterfactual independent-training outcomes. Representative diagnostic figures use the smallest seed, never the best seed.

## Required limitations in the paper

Discuss selector-versus-network bottlenecks, synthetic drift realism, repeated data in the reference protocol, tuning sensitivity, stochastic variance, numerical stability, and baseline strength. Explain whether useful expert rankings actually changed. Null and adverse effects remain in the tables.

Each paper figure must link to its source run IDs, config/data hashes, and generation command. The code and report verify artifacts; they do not certify scientific novelty, exact reproduction, or submission readiness.

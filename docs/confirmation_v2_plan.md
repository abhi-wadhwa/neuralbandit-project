# Locked short-horizon confirmation

Declared after exploratory sensitivity results and before executing any learner on seeds 3000–3019. This is the final study of the present review, regardless of its outcome; do not extend the seed set or search another setting until a favorable result appears.

The exploratory cohort showed the most consistent combined-estimator gains at action exploration .05 and neural learning-rate multiplier .1. These values are selected, not claimed independently validated. Copy their exact floating-point rates from the sensitivity config. All four methods use the same new streams; the three neural methods use the same committee widths, initial weights, lower rates, and exploration.

Run 20,000 rounds on the unchanged stationary and irregular synthetic families, with seeds 3000–3019 and methods original NB2, marginal-only NB2, combined marginal/shared NB2, and fixed-alpha-one LinUCB. Total: 160 runs / 3.2 million rounds. No tuning or optional stopping occurs within this cohort. Seeds 4000 and above remain reserved for later long-horizon main evaluation; the existing main evaluation/ablation configs move to 4000–4009.

**Primary comparison:** combined versus matched original on irregular drift, original-minus-combined final cumulative expected pseudo-regret. Use the unchanged analyzer's paired whole-seed bootstrap interval and two-sided exact sign test. Treat a favorable mean with interval entirely above zero and sign p<.05 as support on this declared short synthetic protocol, not universal superiority or an exact source-paper reproduction.

The unchanged analysis script yields 15 Holm-adjusted secondary reward/regret contrasts across the two environments: original versus each other method, excluding the single primary endpoint, plus combined versus marginal-only. These include marginal-versus-original and the shared-feedback incremental comparison. No factorial interaction is computed because shared-only is absent. Keep the source and analysis script hashes fixed. Diagnose mechanisms descriptively without adding favorable post-hoc significance tests.

If shared feedback does not show added value over marginal-only, do not claim it as the successful contribution. Report the simpler method's prespecified secondary evidence and compute cost. Report LinUCB even if it dominates the neural methods. An observed improvement here still requires real-data validation, stronger tuned neural/nonstationary baselines, and longer horizons before a broad claim.

Retain all outcomes and failed runs. Do not pool this cohort with the exploratory grid and then call the pooled statistic held out. Each source/config/plan hash is saved in `artifacts/confirmation_v2_plan.json` before launch; the resolved config, not platform line endings in YAML, defines the scientific run identity.

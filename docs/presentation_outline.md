# Final presentation and demonstration outline

1. Problem: contextual bandits, selected-action feedback, and changing reward relationships.
2. Source paper: how NeuralBandit2 selects neural configurations and updates the committee.
3. Limitation/hypothesis: persistent selector evidence might delay switching, but network relearning may be the true bottleneck.
4. Extension: one discounted log-weight update, with all other primary-comparison components held fixed.
5. Experimental controls: original, reset, uniform, fixed network, contextual baselines; paired seeds; no hidden labels or change points to learners.
6. Evidence: actual reproduction, primary comparison, stationary tradeoff, ablations, and uncertainty. Clearly label pilot evidence or missing comparisons.
7. Mechanism: inspect selector probabilities and current-bank performance. Explain what these diagnostics cannot establish.
8. Demo: run an offline synthetic smoke configuration, inspect the selected-action API, show a checkpoint/resume test, and regenerate a report from saved runs.
9. Limits and future work: use measured evidence to identify the next useful experiment.
10. Questions: be ready to explain action versus model propensity correction, why multiplying all weights by one decay constant does nothing, seed-level uncertainty, and the boundary between reproduction and extension.

Use saved offline artifacts as a fallback for the live demonstration. Do not rely on a fresh dataset download or a long sweep during the presentation.

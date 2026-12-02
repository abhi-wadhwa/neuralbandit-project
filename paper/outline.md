# Paper outline: Forgetting at the Selector

Status: evidence-dependent outline. No results are asserted here.

Target: a 6–8-page ACM Web Conference course report. Confirm whether the instructor includes references in the page limit before final layout.

1. **Introduction and question (about 0.75 page).** Partial-feedback contextual decisions, adaptation after reward changes, and the proposed selection-layer intervention. State the hypotheses without promising gains.
2. **Related work (about 0.5 page).** NeuralBandit; EXP3 and restarting/forgetting; nonstationary contextual and modern neural baselines. Distinguish an empirical extension from a new general forgetting principle.
3. **Reproduction and method (about 1.25 pages).** Original committee/selector, sampled-action importance correction, all-model played-action updates, discounted log-weight equation, exact no-forgetting reduction, and documented ambiguities. Cite the reproduction contract.
4. **Experimental design (about 1 page).** Two experiment tracks, data/encoding, synthetic generator, information boundary, tuning/evaluation split, paired seeds, comparator definitions, compute, and planned primary endpoint.
5. **Results and ablations (about 2 pages).** Insert only verified tables and figures: primary paired effect, stationary tradeoff, drift families, source reproduction, reset/uniform/fixed controls, half-life sensitivity, and runtime. Report uncertainty and failures.
6. **Mechanism and limitations (about 0.75 page).** Selector inertia versus stale networks, whether expert ranks change, current-bank diagnostics, artificial drift, and limits of any generalization claim.
7. **Conclusion and reproducibility (about 0.25 page).** State what the evidence supports, including null results. Link the frozen code/config/data manifests and commands.

Suggested figures: paired cumulative curves; selector probabilities and expert scores around a change; half-life/stationarity tradeoff; compute versus reward. Tables: reproduction deviations, primary/secondary effects, baseline/ablation outcomes.

Do not replace missing experiments with illustrative numbers. Pilot plots must be labeled pilot if included. `report.json`, `per_seed.csv`, and the run manifests provide the traceability layer for final figures.

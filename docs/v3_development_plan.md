# Version 3: learning mechanism development and one confirmation

Declared before online development outcomes. The earlier v2 confirmation established a marginal-weighting gain over matched NB2, but LinUCB remained stronger and shared selector feedback added no clear benefit. This follow-up investigates fitting, risk weighting, and expressivity without modifying the selector.

## Fixed development matrix

Run seeds 5000–5009 on stationary and irregular synthetic environments, 20,000 rounds each. These are development seeds, also used by privileged environment probes; they are not held out. Use the existing 20-dimensional, seven-action generator, irregular dwell 4000–7000, action exploration .05, selected-model EXP3 with model exploration .1, widths [1,5,25,50,100], and the exact v2 rates [.001,.010000000000000002,.1]. Keep online reward feedback Bernoulli and chosen-action only.

Eight factorial candidates cross normalized marginal IPS versus unweighted regression, half-squared error versus binary cross entropy (BCE), and zero-initialized hidden biases absent versus present. Output biases are absent. BCE scale .25 matches the output gradient of half-squared error only at predicted probability .5; it is not a global equivalence. Hidden-bias activation consumes no initialization RNG. Include the v2 marginal-only, summed-IPS MSE candidate as the neural anchor and alpha-one LinUCB with intercept as a strong external control. Total: 200 runs, four million online rounds. Enable actual parameter-step norm diagnostics for every neural method.

Normalized IPS is 1/(K p), which is the summed-IPS gradient divided by K. Its improvement, if any, is an update-scale result, not a new unbiasedness claim. Unweighted regression targets a behavior-weighted surrogate gradient and changes the projection under misspecification. Online policies produce different feedback, so online contrasts estimate total algorithm effects. The separately frozen fixed-log replay provides matched-feedback diagnostics. Biased logging lowers effective sample size even when every action has positive probability.

## Selection and stopping

Select the single neural factorial candidate with the smallest mean final expected pseudo-regret per round, equally weighting the two environments and ten seeds. Break exact ties lexicographically by label. Proceed to confirmation only if its score is strictly below the v2 marginal anchor. Do not choose on saturation, runtime, Brier error, individual models, or an especially favorable environment. Development comparisons and interactions are descriptive, not confirmatory. Retain every outcome and failure. No outcome-driven additions to this grid.

If eligible, freeze the selected configuration and evaluate it once on seeds 6000–6019 with the v2 anchor, normalized_mse scale-only control, the selected candidate's matched opposite-weighting counterpart, and LinUCB; deduplicate identical labels. Use the same two environments and 20,000-round horizon. The primary endpoint is v2-anchor-minus-candidate final expected pseudo-regret in the irregular environment. Use a whole-seed paired bootstrap 95% interval and two-sided exact sign test; support requires positive mean, interval above zero, and p<.05. All additional declared method comparisons and the stationary endpoint form a separately enumerated Holm secondary family, frozen before confirmation. Report realized reward and computational cost as secondary descriptions. Do not extend the final cohort or tune again in this iteration regardless of outcome.

## Scope and provenance

Seeds 4000–4009 remain reserved for the future main study. Seeds 6000–6019 must not be opened until selection, configuration, and analysis protocol are frozen. Do not pool development and confirmation. Source identity is frozen at d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653; source changes require a new scientific version. Record plan, resolved configuration, code, and analyzer hashes. The development analyzer may be implemented while runs execute, but selection is fixed here; the confirmation analyzer is frozen before its cohort starts.

These small synthetic studies do not reproduce the original paper's full empirical claims, establish a new regret theorem, or justify general superiority. Neural SGD does not inherit a regression-oracle regret bound without the required oracle and realizability guarantees. Any successful candidate still needs longer horizons, real data, tuned modern baselines, and independent replication.

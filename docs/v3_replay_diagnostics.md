# Fixed selected-feedback diagnostic

This protocol is defined before execution. It isolates neural fitting from policy-driven action selection and committee selection. It is not an online bandit comparison or an offline policy-evaluation estimate.

## Locked design

- Four development worlds, seeds 5000–5003, stationary production synthetic generator, 20 context dimensions, seven actions, nonlinear scale 1.0 (effective stationary scale .25).
- 4,000 contexts and selected Bernoulli rewards for training; 1,024 independent fixed test contexts for privileged evaluation only.
- Two logging policies: uniform; and `.05/7 + .95*softmax((x@W/sqrt(20))/.2)`, with W sampled independently of the world parameters and learners. Both use the same source contexts, potential outcomes, and action-selection uniforms. Each policy creates one immutable `(x, action, scalar reward, propensity)` log shared by every model.
- Fifteen independent committee members: widths `[1,5,25,50,100]` crossed with learning rates `[.001,.01,.1]`. Every cell starts from exactly the same input/output weights. Bias arrays start at zero; output biases remain fixed at zero.
- Eight factorial cells: hidden bias off/on × half-squared loss/BCE × no weighting/normalized IPS. BCE loss scale is .25; half-squared loss scale is 1.0. Normalized IPS is `1/(7p)`; no weighting is one.
- One original-style anchor: hidden bias off, half-squared loss, summed IPS `1/p`.
- One ridge control per log, fit only to each action's selected observations, regularization one and a regularized intercept. It is neither tuned on the test contexts nor given unselected rewards.

The fixed representative neural model is **width 25, learning rate .01**. All fifteen models and the policy derived from the mean of their predictions are reported. There is no learned selector and no best-member selection using oracle evaluations. The budget is 72 committee fits × 4,000 selected observations = 288,000 committee updates, plus eight ridge fits. Each committee update trains the selected action's network in every member.

The [script](../scripts/v3_replay_diagnostics.py) writes the source/script-hashed protocol, generates and hashes all logs and private test data, then writes the final plan before fitting any candidate. It refuses to overwrite an existing output directory. The experiment must wait for the parent's scientific source freeze; source hashes are checked after each log. Execution uses one process and one BLAS thread.

## What the contrasts mean

Under uniform logging, normalized IPS is exactly one. Every pair with the same architecture/loss must have **bitwise identical final parameter arrays and test predictions** between normalized IPS and no weighting. This is an executable arithmetic/integration invariant, not merely approximate equality of mean performance.

Under context-dependent logging, normalized IPS estimates the uniform-action expected risk at each context, whereas unweighted updates emphasize frequently logged actions/contexts. Both target the same conditional mean under correct pointwise specification; they differ under finite samples, model restrictions and optimization. Thus a difference does not by itself show propensity bias in a correctly specified conditional reward model.

Summed IPS is exactly seven times normalized IPS at the gradient level. Its difference from normalized IPS at fixed nominal learning rate includes a deterministic step-scale change. It cannot be described solely as an uncertainty-estimation or bias-removal advantage.

At prediction .5, BCE with scale .25 and half-square loss have matching output-logit gradient factors. Away from .5 they differ: the half-square gradient includes `p*(1-p)`, while BCE does not. The chosen scaling is a local initialization control, not equivalence of both objectives or learning rates throughout training.

The hidden-bias contrast uses matching initial predictions and weights. Any later change includes both increased representational freedom and altered optimization, so this experiment alone cannot fully separate those mechanisms. The earlier noiseless full-information diagnostic provides complementary evidence about the architecture's constraints.

## Fixed outputs and interpretation

Report per-model test Brier excess `mean((prediction - true_mean)^2)`, expected Bernoulli log loss and its excess over oracle entropy, greedy-policy expected regret, prediction saturation below .01 or above .99, and mean/maximum actual parameter-update L2 norm over the 4,000 observations. The update norm includes trainable hidden biases when enabled. For linear ridge scores, probabilities are clipped to `[1e-12, 1-1e-12]` for proper scoring, while greedy actions use the original score ordering; report the clipping fraction.

The fixed test means remain evaluator-only. Training routines accept a `SelectedLog` containing only contexts, selected actions, observed scalar rewards and logging propensities. No unselected reward, true probability, selected-policy return, or probe metric enters updates, early stopping, replay, or within-run candidate selection. Final checkpoints and full test predictions are retained for exact-pair checks and independent review.

Use descriptive paired differences across the four worlds. This small diagnostic is not a significance screen, confirmatory method selection, or evidence of online regret improvement. A good prediction model on an exogenous log still needs a suitable online exploration mechanism. A poor result on this weakly nonlinear stationary generator should prompt fitting/coverage diagnosis before adding selector complexity. Seeds 4000-range and 6000-range remain untouched.

## Execution and recorded results

Completed after the parent froze scientific source `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653` and reported 152 passing tests. All 72 neural fits (288,000 committee updates) and eight ridge fits completed. Scientific source files remained unchanged. The default artifact directory is `artifacts/v3_replay_diagnostics`; the commands are:

```powershell
.venv/Scripts/python.exe scripts/v3_replay_diagnostics.py
.venv/Scripts/python.exe scripts/analyze_v3_replay.py
```

These commands refuse existing output directories; use new `--output` paths to reproduce rather than overwrite the recorded evidence. The [experiment manifest](../artifacts/v3_replay_diagnostics/manifest.json) links the frozen protocol and data plan. The [independent analysis](../artifacts/v3_replay_analysis/report.md) verifies all 72 checkpoint hashes, independently recomputes the primary Brier excess and greedy regret from saved predictions, and reports all 290 cell/model aggregate groups. It includes all fifteen members, prediction ensembles, and ridge controls. No member was chosen by these test results.

All sixteen uniform-logging normalized-IPS/no-weighting pairs had **exactly identical final parameter arrays and test predictions**. All nine neural cells shared identical initial parameter arrays within each world/log. The [equivalence record](../artifacts/v3_replay_diagnostics/uniform_exact_equivalence.json) and retained checkpoints support these checks.

### Fixed representative: width 25, learning rate .01

Mean held-out greedy-policy regret across the four worlds, lower is better:

| Cell | Uniform log | Context-dependent log |
|---|---:|---:|
| No hidden bias, MSE, no weighting | .125655 | .130923 |
| No hidden bias, MSE, normalized IPS | .125655 | .147076 |
| No hidden bias, BCE, no weighting | .125400 | .129342 |
| No hidden bias, BCE, normalized IPS | .125400 | .146810 |
| Hidden bias, MSE, no weighting | .125052 | .130283 |
| Hidden bias, MSE, normalized IPS | .125052 | .146776 |
| Hidden bias, BCE, no weighting | .125408 | .128612 |
| Hidden bias, BCE, normalized IPS | .125408 | .146771 |
| No hidden bias, MSE, summed IPS anchor | .113980 | .157583 |
| Ridge on exactly the same selected log | **.034548** | **.043526** |

The neural–ridge gap remains large when models receive identical exogenous feedback and no selector affects their training. This rules out policy-driven action starvation or EXP3 selection as the sole explanation of the gap under this diagnostic. It does not establish that ridge will dominate every neural model, training budget, optimizer, or nonlinear environment. The small hidden-bias and scaled-BCE changes do not materially solve fitting at the fixed representative setting.

Representative-model Brier excess under uniform logging is .021837 for unweighted MSE, .021619 for unweighted BCE, .020016 for summed-IPS MSE, and .009757 for ridge. Under context-dependent logging it is .023632, .023264, .040390, and .012532 respectively. Ridge's context-dependent log-loss excess (.054797) is slightly worse than unweighted neural MSE (.049774) despite much better greedy regret, because clipped linear predictions can be overconfident. Different prediction and decision metrics should remain visible.

All representative neural saturation fractions are zero, so the representative's fitting gap is not explained by saturation alone. This is distinct from the high-rate stress cells: width25/lr.1 under the context-dependent summed-IPS anchor has mean saturation **81.15%** and regret .212164. The full report retains that outcome rather than averaging it out.

### Weight variation and learning-rate confounds

Context-dependent logs contain 353–791 observations per action across the four worlds; every action is observed substantially. Nevertheless, normalized-IPS effective sample size is only **450.7–533.0 out of 4,000**, versus exactly 4,000 under uniform logging, and maximum normalized weight is almost 20. This effective sample size is an aggregate importance-weight diagnostic, not a guarantee of downstream prediction precision or per-action coverage.

For the fixed no-bias MSE representative under context-dependent logging, the mean parameter-step norm is almost unchanged: .003237 unweighted versus .003248 normalized IPS. The mean of each world's maximum step norm grows from **.004762 to .084254**, about 17.7 times. Mean greedy regret worsens from .130923 to .147076. This is consistent with rare large updates harming finite-sample optimization; it is not proof that importance weighting is always harmful or that unweighted fitting solves misspecification.

The summed-IPS anchor improves the representative under uniform logging (.125655 → .113980) but worsens it under context-dependent logging (.130923 → .157583). Consequently “always reduce the gradient” is not supported. Under uniform logging the anchor simply supplies a seven-times larger effective step. Under the biased logger its larger steps interact with weight variability. This motivates matched effective-step controls and optimizer/replay diagnostics rather than attributing the entire difference to unbiasedness.

### Prediction ensembles and next causal step

Mean-prediction ensembles improve over the fixed representative but remain well behind ridge. No-bias unweighted MSE ensemble regret is .102174 uniform / .106939 context-dependent; corresponding BCE values are .100717 / .106017. The summed-IPS MSE ensemble gives .109868 / .166073. These are policies formed from averaged predictions, not uniformly sampled experts, learned EXP3 selectors, or oracle best-in-bank policies.

The next justified test is whether additional controlled training on the **same selected data** closes the fitting gap: hold architecture, data, loss and effective step scale fixed, compare one pass with a fixed replay budget, then compare optimizers under the identical replay schedule. The data in this experiment are stationary, so these conclusions do not resolve replay-age selection under drift. A replay/optimizer improvement must subsequently be evaluated online with matched exploration and baselines. No unseen 4000-range or 6000-range seed was used here.

## One explicitly exploratory fitting-budget follow-up

After inspecting the preceding results, one additional fixed experiment was authorized and its [protocol](../artifacts/v3_replay_budget/protocol.json) recorded before fitting. It uses the same eight already-inspected logs, fixed width25/.01 representative, no hidden/output biases, half-squared loss, unweighted selected feedback, and unchanged SGD. It compares one pass with ten passes, with no optimizer search or additional candidate. Epoch one preserves the original order; epochs two through ten use deterministic shuffles from `SeedSequence([seed,530,epoch])`. Only epochs one and ten are evaluated. There is no early stopping, new data, or true-mean training target.

The single member's initial parameters were extracted from its position in the original full committee initialization. **All eight first-pass final parameter arrays and test predictions exactly match the prior full-bank representative**, proving this is a continuation of the same fitted model. The completed budget is eight trajectories × 40,000 selected-action updates = 320,000 updates, each using only 4,000 distinct observed rewards. Additional passes repeat the existing noisy reward labels; they do not create fresh reward realizations.

| Logger | Passes | Brier excess | Log-loss excess | Greedy policy regret | Mean training seconds |
|---|---:|---:|---:|---:|---:|
| Uniform | 1 | .021837 | .045996 | .125655 | .129 |
| Uniform | 10 | .015379 | .032747 | .080951 | 1.319 |
| Context-dependent | 1 | .023632 | .049774 | .130923 | .131 |
| Context-dependent | 10 | .017421 | .036997 | .100802 | 1.331 |

All eight paired greedy-regret differences favor ten passes. Recorded saturation remains zero. This demonstrates useful additional fitting on the exact same observations under this fixed training schedule. It is exploratory descriptive evidence on four worlds and an already-seen test grid, not an independent confirmation or a reason to revise the frozen online candidate matrix. The comparison includes the declared additional-pass shuffling; it does not separately identify shuffling versus repeated SGD.

Compared with the same-log ridge regrets .034548 and .043526, ten passes close roughly **49% of the original uniform neural–ridge gap** and **34% of the context-dependent gap**, leaving a substantial remainder. Thus training budget is one concrete contributor, but these data do not establish that replay fully resolves the fitting problem. The single-model timings exclude evaluation/checkpoint I/O and were measured while other experiments ran, so they describe approximate compute cost rather than isolated hardware benchmarks. No conclusion about replay on drifting data follows from this stationary test.

The [script](../scripts/v3_replay_budget.py), [metrics](../artifacts/v3_replay_budget/metrics.csv), [exact-replay checks](../artifacts/v3_replay_budget/epoch1_exact_equivalence.json), and [manifest](../artifacts/v3_replay_budget/manifest.json) retain the protocol, input hashes, sixteen checkpoints, and output hashes. All sixteen checkpoint hashes and Brier values were independently rechecked. A post-execution Ruff import-order correction is recorded in [formatting provenance](../artifacts/v3_replay_budget/formatting_provenance.json); the exact originally executed [script](../artifacts/v3_replay_budget/executed_script.py) is retained and matches the protocol hash. No scientific source file or frozen online experiment configuration was changed.

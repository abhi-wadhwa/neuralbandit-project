# V3: why the neural committee trails LinUCB

December 2, 2026. This is a development-only causal audit, not a new bandit-performance claim. It uses fresh worlds 5000–5009; neither the reserved 4000-range main-evaluation seeds nor the 6000-range final-confirmation seeds were accessed. No `src` files were changed by this audit.

**The stationary benchmark is almost solved by an affine predictor, and the reference neural architecture can also learn an equally useful policy under favorable supervised training. The large stationary online gap therefore cannot be explained principally by lack of neural expressivity.** Hidden biases address a real representational defect in the harder regimes, but their observed benefit is much too small on the stationary regime to explain the existing neural–LinUCB gap. Feedback coverage, estimator variance, optimization, and selection remain separate causes to test.

## Executed fixed oracle diagnostic

The standalone [script](../scripts/v3_environment_diagnostics.py) writes its settings and source hashes before computing results and refuses to overwrite an existing output. The authoritative MSE experiment is in [artifacts/v3_environment_diagnostics_mse](../artifacts/v3_environment_diagnostics_mse/manifest.json).

For each of ten seeds, the script evaluates generator regimes 0 and 1, with independent sets of 8,192 training and 8,192 test contexts. They are uniform on [-1,1]^20 with seven actions. Nonlinear scale is explicitly 1.0, giving effective scale .25 for regime 0 and 1.0 for regime 1. Targets are the **true conditional reward probabilities or logits for all actions**, not sampled online rewards. Oracle information never enters a deployed learner.

The neural diagnostic consists of seven independent width-25 sigmoid hidden networks and sigmoid reward outputs, matching one committee member's topology. Both arms share exactly the same initial W1/W2, zero initial hidden biases, batch indices, training examples, Adam optimizer (.01), 400 updates, and batch size 512. One arm trains hidden biases; the other fixes them to zero. Output biases remain zero in both arms. The loss is mean squared error on sigmoid outputs, with no inverse-propensity factor because this is fully observed supervision. Results are retained at initialization, 100 steps, and the prespecified final 400 steps; no checkpoint was selected by test performance.

The first oracle run had already launched before the parent requested the more specific MSE/hidden-bias-only control. That first run used soft-target cross-entropy and trained both hidden/output biases, and is preserved in [v3_environment_diagnostics](../artifacts/v3_environment_diagnostics/manifest.json) with its exact [executed script](../artifacts/v3_environment_diagnostics/executed_script.py). It was not used to select a seed subset, step budget, or winning checkpoint. The MSE experiment uses all ten initially declared seeds and is the basis of the neural table below. The oracle regression and analytic calculations are unchanged between runs.

### Historical oracle source provenance

Both oracle probes ran **before** the later `d8ea6a...` scientific source freeze used by selected-feedback replay and online development. In their plans, `source_hash=6d02fc...` identifies only `src/neuralbandit/environments/synthetic.py`, not the combined runner source identity. `committee_hash=b007040e...` identifies the pre-v3 committee file, available exactly in Git commit `55354ffd2f775cf212c09e71107657ba2e576316` and still present at `2321d315c3b0b775437739bf633010e597d2c099`. The later v3 committee file has hash `1e48419a...` and must not be described as the source used by these earlier probes.

The committee dependency is narrow: the script instantiates a zero-bias width-25 committee, reads its W1/W2 parameters, and verifies the algebraic logit-symmetry identity. It does **not** use the production committee's prediction, gradient, or update methods to train the oracle networks. Oracle training uses the standalone PyTorch `OracleNetwork` and Adam defined in the diagnostic script. This distinction explains why the oracle experiment is informative about the original topology while remaining separate from the later production implementation changes.

The authoritative MSE script SHA-256 is `34b609fba90f91454db61fcd8ea40fbcc61e3df029970e625235d9b513458a36`; it exactly matches the current [script](../scripts/v3_environment_diagnostics.py). The preliminary BCE script is already archived with its matching `06e0fc21...` hash. The exact historical [committee file](../artifacts/v3_environment_diagnostics_mse/committee_at_execution.py) and a machine-readable [provenance clarification](../artifacts/v3_environment_diagnostics_mse/provenance_clarification.json) are now retained without modifying the original plans or recorded results. Git commit `2321d3...` also contains byte-identical generator, `pyproject.toml`, and `uv.lock` files for this probe.

To reproduce the MSE probe with the exact historical committee dependency, create an isolated checkout and copy the hash-matching standalone script into it. From the current project root, using a new destination:

```powershell
git worktree add --detach ..\neuralbandit-oracle-reproduction 2321d315c3b0b775437739bf633010e597d2c099
Copy-Item scripts\v3_environment_diagnostics.py ..\neuralbandit-oracle-reproduction\scripts\v3_environment_diagnostics.py
Push-Location ..\neuralbandit-oracle-reproduction
uv run --frozen --extra oracle python scripts/v3_environment_diagnostics.py --output artifacts/reproduced_v3_oracle_mse
Pop-Location
```

These are reproduction instructions only; this provenance audit did not execute new fits. Running the script directly against the current checkout uses the later committee dependency and records that new file hash; it should be labeled a reproduction under updated source, even though the symmetry check uses the unchanged default topology. The `d8ea6a...` identity in the final development-launch audit below applies to the later replay/online stage, not retrospectively to these oracle probes.

### Mean per-context policy regret on independent test contexts

Lower is better; values average ten worlds. This table compares privileged diagnostics with each other, not attainable bandit learners.

| Diagnostic | Regime 0: low nonlinear scale | Regime 1: high nonlinear scale |
|---|---:|---:|
| Constant action fitted to train means | .107370 | .181641 |
| Reward OLS, no intercept | .029427 | .059433 |
| Reward OLS, intercept | **.003653** | .038094 |
| Linear-logit OLS, intercept | .003587 | .038242 |
| Exact odd teacher basis, intercept + x + sin(3x) | .001124 | .015346 |
| Full teacher basis, including x0*x1 | .000000 | .000000 |
| Width-25 neural, no biases, 100 steps | .003752 | .038038 |
| Width-25 neural, no biases, 400 steps | .003754 | .038246 |
| Width-25 neural, hidden biases, 100 steps | .003740 | .037976 |
| Width-25 neural, hidden biases, 400 steps | **.003435** | **.027054** |

The world oracle mean reward is .706336 in regime 0 and .776714 in regime 1. Uniform action mean reward is .499921 and .489174 respectively. Affine reward regression leaves only .00365 reward per round of nonlinear headroom in the stationary regime. The much larger observed online neural shortfall cannot be repaired solely by expressing that headroom.

At 400 steps, neural test RMSE is .02960 without hidden bias versus .02869 with it in regime 0, and .10612 versus .09432 in regime 1. The paired hidden-bias policy-regret improvement is positive on all ten worlds in both regimes, but its mean magnitude is only .000319 in regime 0 and .011191 in regime 1. These are descriptive development results, not a confirmatory statistical claim or an online effect. All neural prediction saturation fractions (<.01 or >.99) are zero at the recorded checkpoints. Thus the heavy saturation seen in earlier online runs is not an unavoidable consequence of the target probabilities or network initialization.

The oracle neural test regret in regime 1 still exceeds the exact odd-basis diagnostic's .01535. This establishes remaining fitting/finite-width headroom under the fixed budget beyond the specific missing even interaction. It does not identify which optimizer, width, or training budget closes that gap. At regime 0, the no-bias network reaches its near-linear policy by 100 updates. More iterations of the same favorable offline setup do not materially improve it through 400 updates.

**Important control limits:** supervised targets are noiseless; every example exposes all seven actions; training reuses examples about 25 times on average. Those differ from online bandit feedback simultaneously. Consequently the diagnostic establishes representational feasibility and conditional fitting behavior, not that Adam alone fixes the online method. OLS fits reward means while the full teacher basis fits true logits using known generator features; the latter is an implementation/realizability check, not a fair deployable competitor.

Machine-readable evidence: [oracle_regression.csv](../artifacts/v3_environment_diagnostics_mse/oracle_regression.csv), [oracle_neural.csv](../artifacts/v3_environment_diagnostics_mse/oracle_neural.csv), [world_symmetry.csv](../artifacts/v3_environment_diagnostics_mse/world_symmetry.csv), [locked settings](../artifacts/v3_environment_diagnostics_mse/plan.json). The full teacher basis reproduces independent probabilities to absolute tolerance 1e-12; the separately implemented generator probabilities match the production environment to 1e-14.

## The precise no-hidden-bias limitation

It is inaccurate to say the reference network cannot learn an intercept. Hidden sigmoid activations are .5 at x=0, and a neuron with zero input weights supplies a constant. The issue is a stronger symmetry constraint on the **output logit**.

For one action, write its logit as

`g(x) = b_out + sum_j v_j sigmoid(w_j^T x)`.

When hidden biases are zero, `sigmoid(z) + sigmoid(-z) = 1`, so

`g(x) + g(-x) = 2*b_out + sum_j v_j`.

The right side is constant in x. Adding only an output bias does not remove this constraint. The implemented teacher logit is an intercept plus odd linear/sine terms **and** an even varying term `scale * interaction[a] * x0*x1`. Under the symmetric uniform context distribution, that term is orthogonal to every odd function and to a constant. Since E[x0^2*x1^2]=1/9, every such no-hidden-bias network has per-action logit mean squared error at least

`scale^2 * interaction[a]^2 / 9`.

Averaging over actions and the ten audited worlds gives .006685 for regime 0 and .110674 for regime 1. Direct antithetic test probes yield .006667 and .110192 for the teacher's even-logit component, consistent with sampling error. The exact symmetry identity was also numerically checked with actual project committee parameters to 1e-12. This argument is a direct algebraic derivation, not an appeal to a generic neural-network theorem.

This is a **logit regression** lower bound. It is not a lower bound on reward MSE, action error, or bandit regret: different logits can induce the same optimal action, and the outer sigmoid changes the metric. Hidden biases make the exact even-function obstruction disappear, but do not guarantee that finite-data optimization will exploit this ability. Supplying x0*x1 directly would also remove this particular obstruction; using that known teacher feature as the proposed real-world method would be artificial unless explicitly framed as a diagnostic positive control.

## Separate the four causal questions

| Question | Controlled comparison | What the current evidence says | What remains unproven |
|---|---|---|---|
| Representation | Same oracle targets, initialization, optimizer/budget; hidden bias off/on | Reference topology can fit near-affine policy; hidden bias helps high-scale teacher | Useful online gain, stronger nonlinear task generalization |
| Optimization | Same fixed logged examples, architecture and batch schedule; optimizer/loss/step scale varied individually | Favorable supervised training avoids saturation; online settings previously saturated | Adam, replay, biases or loss alone is the cause |
| Feedback/exploration | Same model and training rules; common exogenous uniform action log versus own-policy feedback | Existing selected-arm feedback is sparse for unrecommended actions | Whether coverage, weighting variance or nonstationarity dominates |
| Selection | Same frozen/evolving bank and shared training log; original/global/uniform/contextual selection evaluated without affecting bank | Prior expert coverage shows much opportunity is context/time dependent | A deployable selector can realize that oracle opportunity |

Do not use the best expert at each context as though it were an achievable global selector. Do not compare selector variants with different training trajectories and assign their entire difference to selection. Do not claim increasing architectural complexity fixes a predominantly statistical or feedback bottleneck.

## Proposed next matched-data diagnostic

Before any new run, freeze a single exogenous log for each development world: contexts, actions drawn uniformly and independently of all candidate learners, observed Bernoulli reward for the chosen action, and propensity 1/7. Use a fresh declared development range such as 5010–5019; this document does not access those worlds. Every model receives the same ordered scalar feedback and none receives potential rewards, true means, or counterfactual actions. Keep private fixed probe contexts separate for evaluation only. The log removes action-distribution differences and selector effects from representation/optimization comparisons.

Use these controls at a fixed data budget and disclose compute separately:

1. Fit an intercept linear reward model to the common log; compare a closed-form ridge fit with an online linear SGD fit to reveal optimization cost within the same simple representation.
2. Fit reference width-25 no-bias sigmoid networks and hidden-bias-only networks to exactly that log. Begin with the same selected-arm square-loss update. Since uniform propensity is constant, inverse weighting multiplies every gradient by seven; fix and report the effective step size rather than accidentally treating this as an estimator advantage.
3. Compare one-pass SGD against a fixed replay schedule on the same data and architecture, then compare SGD versus Adam on that **same replay schedule**. A combined optimizer-plus-replay change is a candidate algorithm, but it cannot identify either mechanism separately. Record number of sampled labels, gradient evaluations, replay age, compute, and memory.
4. Compare square loss and Bernoulli cross-entropy separately with the same optimizer and data schedule. Their gradients differ by a sigmoid-derivative factor, so loss changes can affect recovery from saturated predictions. A theoretical gradient difference is not an empirical online guarantee.
5. After the selected model can fit the common noisy log, evaluate it online with a declared exploration mechanism and retain matched original and intercept LinUCB baselines. Confirm source settings and hyperparameters before accessing fresh evaluation worlds. If the common-log advantage disappears online, investigate coverage and adaptive data distribution before adding model capacity.

For drifting streams, compare each method under the same window/replay-age rule; otherwise replay mixes old and new functions and adds another confound. A stationary full-history ridge model and a recent-window neural model answer different adaptation questions. Reward IPS estimates or counterfactual policy evaluation are unnecessary for this diagnostic because independent privileged probes are available to the evaluator; they must remain inaccessible to the learners.

## Fixed probe design for the online iteration

Freeze 2,048 context probes from a separate RNG namespace for each world, using paired x/-x contexts when testing symmetry. Record expected reward, prediction MSE, greedy-policy regret, uncertainty/coverage, output saturation and bias/no-bias symmetry residual at initialization and fixed 1,000-round intervals. Probes may be reused for descriptive development diagnostics but must never enter updates, candidate selection within a run, early stopping, or replay.

At each drift boundary, evaluate the **same frozen model weights** on the same contexts under both old and new reward functions, then evaluate learned models at +1,000 and +3,000 rounds. Record the teacher oracle level separately. This separates function shift from learning, and prevents a reward-level change from masquerading as slow adaptation. For committee selection, compute mean expert quality on the entire fixed probe set and its rank changes; one-context snapshots are insufficient.

A direct action-coverage audit should retain counts and effective sample sizes by action, the largest realized inverse weights, and per-action prediction error. Do not feed oracle best-action counts to exploration. Distinguish a policy that fails because useful actions are never sampled from one that receives the samples but fits them poorly.

The current results prioritize stable neural reward fitting and adequate action coverage before a more elaborate selector. A linear component is an informative control and a possible practical component of an extension, but a method that simply switches to LinUCB should not be presented as demonstrating a successful neural contribution. Any proposed residual/ensemble method must include linear-only, neural-only, and combined ablations under identical online data/compute accounting. The 4000 and 6000 seed reservations remain unchanged.

## Final development launch check

A separate light audit checked `configs/development_v3.yaml`, the frozen development plan, and `artifacts/v3_source_snapshot` before interpreting development outcomes. All 31 source/dependency files match both the live files and their frozen hashes. Source identity remains `d8ea6a42b9a19d5cf1a067c226775260936c642d0a8bec5ee0e1f4a3c585c653`; the 200 resolved configurations match the locked configuration hash. There are twenty complete seed/environment groups with ten methods each and identical environment configurations within each group. Constructing the nine neural variants at each of ten seeds, without training, verified identical initial parameter arrays within every group. The machine-readable [check and inventory](../artifacts/v3_environment_finalcheck.json) retains these checks.

The online runner passes only the context to `act`, then passes the selected action's realized Bernoulli reward to `observe`. The agent's update consumes that cached context/action and scalar reward. True expected rewards appear only in evaluator regret and diagnostic calculations; diagnostic outputs are copied and never fed into the agent. There is no observed path from expected rewards, unchosen potential outcomes, or oracle labels into online training. The learner therefore receives one sampled scalar reward each round, not noiseless conditional means or all-action labels.

All online methods with a given run seed share environment contexts, potential outcomes and drift schedule, independently of method actions and worker scheduling. Neural variants share named initialization/action/selector random streams, although their different policies generate different histories and observed rewards. This supports paired **total algorithm** comparisons; it does not make the online feedback identical. The fixed-log replay instead presents identical `(x,a,r,p)` feedback to every fitter and removes selection entirely, addressing a different causal question.

**Seed labels do not identify the same world across the standalone and online studies.** Standalone oracle/replay diagnostics use world seed 5000 directly. The online runner maps run seed 5000 to environment seed **16795619349667106639** and agent seed **2592308743391619141** using named SHA-256 derivation. Other run seeds are similarly derived; the full map is in the audit JSON. Consequently results from direct-seed probes and online runs cannot be paired by the printed seed number as if they used the same latent world. Both remain declared development evidence. The online rates also preserve the previous literal `.010000000000000002`, whereas the standalone representative uses `.01`; this tiny difference is immaterial scientifically but precludes claims of cross-study bitwise trajectory equivalence.

One reporting difference needs explicit labeling: online diagnostic saturation uses probabilities below **1e-6** or above **1−1e-6**, whereas these standalone oracle/replay diagnostics use **.01/.99**. Do not compare the resulting percentages as identical metrics. The online diagnostics also evaluate sparse observed contexts, while the standalone audits use a fixed independent test grid. These differences do not affect within-study paired comparisons.

### Artifact retention and compact version control

At the inventory snapshot, `artifacts/v3_replay_diagnostics` occupies **102.343 MiB**, of which **102.065 MiB** consists of local NPZ logs, evaluator grids, and checkpoints. Its 90 files were untracked. The replay analysis is only **.113 MiB**, the two oracle diagnostic directories together about **.074 MiB**, and the source snapshot **.239 MiB**. Older tracked analysis directories include `methodology_v2_analysis` (19.864 MiB), `methodology_v2_standard` (14.000 MiB), and `confirmation_v2_analysis` (11.492 MiB). Sizes describe the recorded inventory time; live run directories are separate and continue growing.

Keep source/configs, frozen plans, manifests and hashes, concise reports, and compact aggregate/seed-level tables in ordinary version control. Retain large raw NPZ/checkpoint evidence locally, and use a checksummed release archive or artifact store when sharing it. The current ignore rules cover `runs/` and `data/` but do not generally exclude NPZ files under `artifacts/`; use an explicit path-level ignore or explicit staging list to avoid unintentionally committing the 102 MiB replay payload. The complete source snapshot is small and useful. No artifact was deleted or relocated during this audit. Reproduction scripts and retained input/output hashes make the distinction between compact repository evidence and locally retained raw evidence reviewable.

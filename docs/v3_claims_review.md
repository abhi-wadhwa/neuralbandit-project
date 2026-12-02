# V3 claims review: development and held-out confirmation

The development review below was written before inspecting confirmation outcomes. It uses the 200 completed development runs in `artifacts/development_v3_analysis/`: ten seeds, two synthetic environments, 20,000 rounds, ten methods. The frozen rule selected **unweighted_mse**. Its provisional wording is preserved as historical context; the held-out update at the end supplies the final claim. This document does not change the protocol or recommend additional tuning.

## What the empirical contrasts show

Mean cumulative expected pseudo-regret (lower is better):

| Environment | Summed marginal IPS anchor | Normalized IPS MSE | Unweighted MSE | LinUCB |
|---|---:|---:|---:|---:|
| Irregular | 3775.515 | 3772.884 | 3034.947 | 2814.555 |
| Stationary | 2447.198 | 2489.216 | 1826.336 | 655.155 |

The selected candidate reduces development regret relative to the neural anchor by 19.6% and 25.4%, respectively, with positive paired reductions in all ten seeds of each environment. It still has 7.8% more regret than LinUCB in the irregular environment and 178.8% more in the stationary environment. Realized reward rates also increase versus the anchor: .5527 to .5899 irregular and .5944 to .6271 stationary. These are development descriptions, not independent confirmation or selection-adjusted inference.

Every unweighted factorial cell has lower mean regret than every normalized-IPS cell within each environment. The largest separation therefore follows the weighting factor across the tested losses and bias choices. The close ordering among unweighted loss/bias cells does not establish equivalence or prove that BCE and hidden biases are useless. Unweighted BCE has slightly lower stationary mean regret than the selected MSE cell; the locked equal-environment selection rule still chooses MSE. Report the full grid rather than presenting that choice as a universal winner.

The normalized-MSE control divides the anchor's gradients by seven with everything else initially matched. Its near-anchor regret means this particular global learning-rate rescaling does not explain the main gain. It does not rule out other optimization schedules, width-dependent scales, or interactions with the feedback distribution.

## What changes theoretically

Condition on the current history and context. Let `p_a` be the marginal behavior action probability and `g_a` the conditional expected gradient of the selected-action loss. Then

\[
\mathbb E[g_A/p_A]=\sum_a g_a,\qquad
\mathbb E[g_A/(Kp_A)]=K^{-1}\sum_a g_a,\qquad
\mathbb E[g_A]=\sum_a p_a g_a.
\]

Unweighted regression changes the target to a behavior-weighted surrogate, treating the current policy as fixed in the gradient. It is **not** an unbiased estimator of the uniform-action loss, a new importance-weighting correction, or the full derivative through the endogenous policy. Under realizability and adequate support, proper regression losses can share the conditional-mean optimum. Under misspecification, their projections can differ because each action's network shares parameters across contexts. Nonconvex finite-time SGD supplies no automatic consistency or regret guarantee.

Online trajectories diverge after changing the updates. Consequently these online contrasts measure total algorithm effects, including subsequent contexts' action choices and observed feedback. The separate fixed-log replay supports a matched-feedback fitting comparison; its different logger and shorter budget prevent treating it as a causal decomposition of online gains.

## Mechanisms supported as hypotheses, not identified causes

Inverse weighting can produce rare large stochastic updates. Avoiding those weights may improve finite-budget fitting, while behavior weighting can emphasize frequently visited decisions. Both explanations remain plausible; the current experiments do not separate variance, projection, optimization, and policy-feedback effects.

Two diagnostic checks prevent an overly simple story:

- Normalized IPS almost removes the measured extreme-output saturation yet leaves regret near the anchor. Its selector-weighted saturation is zero in irregular and about .000022 in stationary, compared with anchor .0463 and .0541. These are sparse snapshots with the 1e-6 threshold, not evidence that every hidden unit or unsampled time is unsaturated.
- Mean applied parameter-step norms are **larger** for unweighted MSE than normalized MSE: .01067 versus .00850 irregular and .00995 versus .00820 stationary. Thus “the winner takes smaller updates” is unsupported. Parameter norms are neither function changes nor estimates of gradient variance. Width, parameterization, and the changing prediction errors matter.

Selector-weighted prediction MSE also improves versus the anchor, but is measured on each learner's own evolving bank and selector. It is not an independent calibration test. Per-context best-expert gaps use a clairvoyant contextual comparator, not the fixed model attainable by a global selector; they cannot by themselves diagnose poor EXP3 learning. See `v3_theory_audit.md` and `review_algorithm.md` for the finite-time fitting, width sensitivity, and expert-coverage qualifications.

## Novelty and acceptable paper claim

Removing inverse weights from selected-action regression is a familiar modeling choice. Neither unweighted regression, the existing EXP3 selector, nor this factorial ablation establishes a new contextual-bandit algorithmic principle. The defensible contribution is a reproducible empirical investigation of training-objective and optimization choices in this neural committee, including a negative comparison with a strong linear baseline. It remains distinct from a full reproduction of the original paper's experiments. Prior research already discusses regression-based contextual bandits and weighting under misspecification; see the primary-source references in `v3_theory_audit.md`.

**Acceptable current wording:** “On two predefined short-horizon synthetic development tasks, an unweighted selected-action regression variant improved over matched importance-weighted neural committee controls. The improvement persisted across the tested loss and hidden-bias settings, while LinUCB remained stronger. These results motivate, but do not establish, an explanation involving finite-time fitting and behavior-dependent risk weighting. Independent confirmation is pending.”

After confirmation completes, evaluate the locked irregular primary endpoint using its paired mean, bootstrap interval, and exact sign-test rule; preserve the distinction between the sign-balance null and the mean effect. Report the declared Holm-corrected secondary regret family and all controls, including LinUCB. Do not pool development and confirmation, promote unadjusted secondary intervals to simultaneous evidence, or call descriptive diagnostic changes a proven mechanism. A successful confirmation would support superiority over the specified neural anchor on the declared environment and horizon—not general superiority, architectural optimality, a new regret theorem, or a novel method by itself.

## Held-out update: completed confirmation

All 160 frozen confirmation runs completed: four methods, two environments, seeds 6000–6019, and 20,000 rounds. An independent check read every raw `runs/confirmation_v3/*/summary.json`, verified complete paired coverage, and recomputed the paired bootstrap directly without calling the analysis helper. The largest raw-summary versus reported per-seed regret discrepancy was 3.96e-11, consistent with floating-point accumulation. Recomputed primary and control contrasts match `artifacts/confirmation_v3_analysis/`.

| Environment | Anchor mean regret | Normalized MSE | Unweighted MSE | LinUCB |
|---|---:|---:|---:|---:|
| Irregular | 3840.549 | 3893.755 | 3186.114 | 2864.617 |
| Stationary | 2661.195 | 2740.838 | 1927.349 | 639.895 |

The locked irregular primary rule is satisfied: unweighted MSE reduces regret versus the anchor by **654.436 (17.04%)**, with a paired whole-seed bootstrap 95% interval **[571.807, 735.407]**, **20 wins in 20 seeds**, and two-sided exact sign p **1.90735e-6**. Stationary reduction is **733.845 (27.58%)**, interval [628.304, 841.470]. The candidate also beats normalized MSE by 707.641 irregular and 813.489 stationary, winning every paired seed in both environments. These three secondary candidate-versus-neural-control contrasts pass the declared Holm correction (adjusted p 1.71661e-5 each); their displayed bootstrap intervals remain unadjusted.

LinUCB remains decisively stronger: unweighted MSE has **321.496 more regret irregular and 1287.454 more stationary**, losing all 20 paired seeds in each environment. Both differences also survive the declared secondary correction. Confirmation therefore supports the neural-control improvement, including the scale-only control, while directly contradicting a claim that this candidate closes the gap to the linear baseline.

**Final acceptable wording:** “On independently seeded confirmation runs of two predefined synthetic contextual-bandit tasks, unweighted selected-action MSE training reduced the neural committee's cumulative pseudo-regret relative to matched marginal-IPS controls. The predeclared irregular-task primary contrast showed a 17.0% reduction; the stationary secondary contrast showed a 27.6% reduction. The variant also beat a normalized-IPS scale control, but remained worse than LinUCB in every paired seed on both tasks. The results establish a reproducible improvement within this specified neural training setup, not a new algorithmic principle or an identified variance-reduction mechanism.”

These outcomes do not change the theoretical target distinction, novelty assessment, causal limitations, or need for longer-horizon and real-data evaluation above. No further experiments, tuning, source edits, or protocol changes were performed for this claims update.

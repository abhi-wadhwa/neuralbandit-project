# Independent review of integrated V4/V5 claims

Reviewed 3 December 2026. Scope: the current abstract, introduction, method, design, direct-results section, committee-size results, discussion, generated V4/V5 tables, relevant supplement scope statements, completed evidence receipts and learner/diagnostic definitions. No learners, numerical-library imports, inference reruns or heavy jobs were launched. Historical-reference outcomes remain pending and are deliberately not assessed here. This is a scientific text/evidence review, not a final PDF-layout or conference-compliance approval.

**Decision: no blocking numerical or theoretical error found in the integrated V4/V5 manuscript.** The new text accurately reports both favorable and adverse outcomes, keeps study families separate, and does not claim that V5 met its failed confirmation rule. The main manuscript can proceed with the minor wording clarifications below. The presentation has one material disclosure issue that its owner is correcting.

## Priority findings

### P1 — Make the omitted M-IPS failure explicit in the presentation

At review time, `presentation/make_assets.py:349–353` generated a three-method V4 table with matched NB2, UNW and LinUCB. Its footer only said that M-IPS/N-IPS appear in the paper. On changing CoverType, the displayed subset makes UNW appear best even though M-IPS is the actual best method among all five tested methods. This must be explicit in the talk rather than left to another document.

Suggested data-derived sentence: “On changing CoverType, M-IPS makes 24,936.05 mistakes versus UNW's 26,364.65; UNW makes 5.73% more mistakes and loses all 20 paired seeds.” The M-IPS-minus-UNW paired interval is [-1,592.25, -1,254.42], Holm p = 4.387e-5. The portable-release owner has been notified and is implementing the gated disclosure. No equivalent omission exists in the current manuscript abstract or direct-results text.

### P2 — Clarify that the scale/drift crossing does not isolate drift alone

`sections/design.tex:6–11` correctly gives the coefficient as s/4 in even regimes and s in odd regimes, but “Scale and drift are separate factors” can suggest a clean causal contrast at equal nonlinear difficulty. Stationary tasks stay in regime zero, whereas irregular tasks visit regimes with a fourfold larger coefficient even at a fixed configured scale.

Suggested replacement: “Scale and drift are crossed configuration factors; changing regimes also changes the nonlinear coefficient, so the family contrast does not isolate drift at identical difficulty.” Current within-task comparisons remain valid. This clarification does not change any endpoint, analysis or result.

### P2 — Avoid implying that one scale control identifies the target mechanism

`sections/introduction.tex:21` says normalized IPS “separates a change of target from simple update rescaling.” The control preserves the marginal-IPS target and divides its update by K, which tests whether that particular scalar rescaling reproduces the observed improvement. UNW versus N-IPS still changes action-dependent step magnitudes, gradient variance, subsequent parameters and collected feedback alongside the fitted projection. The detailed method/discussion already state these limits correctly.

Suggested wording: “A normalized IPS control tests whether dividing updates by K reproduces the gain while retaining the corrected risk.” This makes the introductory claim agree with the more careful discussion.

### P2 — Keep the framing of fixed selector mechanics local to weighting

`sections/introduction.tex:15–16` asks about both reward-learning and committee-size changes “when exploration and selector mechanics remain fixed.” V5 retains the formula and gamma but changes M, hence gamma/M, the uniform selector mass gamma/M, initialization and sampled-model decisions. `sections/method.tex:84–87` already discloses this correctly.

Optional clarification: “We first hold exploration and selector mechanics fixed while changing reward fitting, then evaluate smaller committees under the same selector rule.” This removes a possible impression that V5 isolates deletion of members from an otherwise identical selector trajectory.

## Verified numerical claims

An independent standard-library-only check compared all **30 generated V4 mean/SD cells** and all **four generated V5 summary rows** with the completed CSVs; every displayed value matched its prescribed rounding. The nine V4 final-analysis artifact hashes still match the passing independent receipt. The V5 per-seed and comparison-table hashes also match its passing verifier receipt. Primary/effect prose and the six V4 effect-table rows were checked against the paired CSVs.

| Claim | Evidence | Review |
|---|---|---|
| V4 completion | 600 planned runs, 18 million rounds; passing receipt checks 3,600 raw inputs | Correct |
| V4 primary original-NB2 minus UNW | 919.266935; 22.359531%; interval [815.174946, 1,036.063670]; 20/20 wins; p = 1.9073486e-6 | Abstract, prose and generated macros round correctly |
| UNW beats matched original NB2 on six tasks | 20/20 wins per task; synthetic relative benefits 22.36–36.60%; CoverType 16.30% stationary, 7.19% changing | Correct, and appropriately restricted to matched extension settings |
| M-IPS beats UNW on changing CoverType | M-IPS 24,936.05; UNW 26,364.65; difference 1,428.60; UNW +5.73% relative to M-IPS | Correct; failure disclosed prominently |
| UNW beats LinUCB only on changing CoverType | 2,581.55 fewer mistakes, 8.92%, interval [2,394.80, 2,775.46], 20/20 wins | Correct |
| LinUCB wins the other five V4 task comparisons | Four synthetic means and stationary CoverType all lower; stationary CoverType difference 3,637.60 | Correct; the text does not incorrectly claim every seed in every task |
| All 23 V4 secondary tests survive Holm | Largest adjusted p = 0.00040245056 | Correct; both positive and negative directions retained |
| V5 primary full15 minus compact | 142.634010, 4.442499%; interval [14.655641, 250.054869]; 8/10 wins; p = .109375 | Correct; support explicitly fails |
| V5 matched-NB2 advantage | Compact improves aggregate regret by 1,441.116442, 31.959803%; 10/10 wins; Holm p = .02734375 | Correct; this combines bank and weighting differences |
| V5 LinUCB advantage | LinUCB lower aggregate regret by 821.254698; 10/10 clusters; Holm p = .02734375 | Correct; no unjustified per-task/per-seed extension |
| V5 exact parameter reduction | 79,821 to 11,025 trainable reward weights; reduction 86.187845% | Correct; counts exclude selector state, nontrainable biases and buffers |
| V5 elapsed time | 7.9284449 to 2.9538938 seconds; observed reduction 62.7431% | Correct; shared-host/diagnostic limits stated and no general speed guarantee claimed |

The claims that all automated tests pass, relocated replay succeeded, and reference acceleration matches recorded continuation tests are outside this narrow numerical audit. They should continue to be backed by the responsible validation records rather than by this review.

## Theory checks

### Fixed-epsilon lower bound is correct and differs from logged cost

Fix history and context. Write g for the selector-weighted mean reward of the members' greedy actions, u for the uniform-action mean, and mu-star for the best action mean. The implemented mixture has mean reward (1-epsilon)g + epsilon*u. Therefore its conditional expected instantaneous pseudo-regret is

`(1-epsilon) * (mu-star - g) + epsilon * (mu-star - u)`.

Since g <= mu-star, this is at least `epsilon * (mu-star - u)`. The statement in `sections/design.tex:59–63` correctly averages over policy action randomization and explicitly denies a bound on every realized trajectory. It also correctly separates this floor from the logged diagnostic. `analysis/diagnostics.py` actually records `epsilon * (g - u)`, the greedy-to-uniform cost, which can even be negative when greedy actions are worse than uniform. The equivalent logged decomposition is `(mu-star - g) + epsilon * (g - u)`.

No floor was numerically measured in V4 and no such measurement is claimed. Do not use the lower-bound identity alone to explain the observed LinUCB gap, or promote it to an unconditional linear-growth theorem without a positive cumulative/average gap condition. The current paper does neither.

### Conditional versus marginal IPS reasoning is sound locally

With pre-action history/context/parameters fixed and reward depending on the selected action rather than which committee member selected it, `P(M=m | A=a,R) = q(m) pi_m(a) / p(a)`. Averaging `G_a/pi_M(a)` over that conditional distribution gives `G_a/p(a)`. Thus the Rao–Blackwell relation holds for a fixed gradient contribution. It does not imply ordered regret when parameters and observed histories diverge, as the text correctly states.

Dividing marginal IPS by K preserves its fixed supervised-risk minimizers and is equivalent to dividing learning rates by K. UNW instead estimates the behavior-weighted surrogate with probabilities held fixed; it is not the full derivative through the behavior policy. The two-context misspecification example gives `(0.9*0.1 + 0.1*0.9)/(0.9+0.1) = 0.18`, versus the uniform-context optimum 0.5. This example is correct. No calibrated uncertainty or regret guarantee is inferred.

### LinUCB caveat is supported by the implemented update

`agents/linucb.py` retains cumulative per-action sufficient statistics and uses a Sherman–Morrison inverse-covariance update with no forgetting. The direct-results and discussion sections appropriately say that its lack of forgetting limits the nonstationary comparison. The counterexample is therefore to these fixed configurations, not to tuned drift-aware linear bandits. Its wins on the other five V4 tasks are still substantive observed results. The neural/LinUCB exploration mechanisms also differ, as disclosed.

### Reduced committee is a total-method comparison

For the bias-free synthetic network, each member/action has d*h input weights plus h output weights. The stated totals `3*7*21*25 = 11,025` and `3*7*21*(1+5+25+50+100) = 79,821` are correct. Reducing M also changes the selector's reward-update coefficient, random initialization and subsequent actions. The detailed method/discussion correctly avoid attributing the observed mean change solely to deletion of fixed members. No noninferiority margin was tested; the manuscript explicitly avoids equivalence and preserved-quality claims.

## Statistical family and endpoint checks

- V3, V4 and V5 have distinct declared primary questions, new seed namespaces and separate development/confirmation stages. The manuscript says locally frozen, not publicly preregistered, and does not pool development with confirmation.
- V4 has 24 UNW-control comparisons: one primary and 23 secondary sign tests. The six-row original-NB2 effect table uses p-values adjusted within the full secondary family, not just the five visible secondary rows. Its caption states this correctly.
- V5 has one aggregate primary across ten seed clusters and 14 secondary tests. Aggregation keeps the four dependent task outcomes within a seed together. It is not an analysis of 40 independent replicates.
- V3's nine-test secondary family is separate. Within-study Holm adjustment does not provide a paper-wide familywise-error guarantee; no such guarantee is currently claimed.
- Bootstrap intervals concern mean paired effects and remain unadjusted. Exact sign tests concern sign balance. Consequently V5's positive mean interval and nonsignificant sign test are compatible, and the composite support decision must remain false.
- Synthetic expected pseudo-regret and CoverType perfect-label mistakes are different endpoints with different horizons. They are not pooled. The main table explicitly distinguishes them and the direct NB2 mechanism comparison from source-reference hyperparameters.
- CoverType seeds randomize one fixed dataset, not independent datasets. Its changes are artificial label shifts; the manuscript says so. No production-Web external validity is claimed.

## Release recommendation

Proceed with integration after the presentation disclosure and the small wording clarifications. Retain the V4 negative results, the V5 failed composite decision, and the modern-neural/forgetting-baseline gaps. Do not rerun exposed cohorts, add seeds to rescue V5, relabel the logged exploration cost as the oracle floor, or use pending reference completion as evidence of numerical reproduction. Final reference review and PDF/slide checks remain separate release gates.

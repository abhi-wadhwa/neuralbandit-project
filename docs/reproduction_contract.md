# Reproduction contract

This is an implementation contract, not a claim that the reference experiment has been completed. Record completed run IDs separately from this contract.

## Source and horizon evidence

Primary source: [Allesiardo, Féraud, and Bouneffouf, NeuralBandit](https://arxiv.org/pdf/1409.8191), printed arXiv v1 dated September 29, 2014. The downloaded PDF, its checksum, and a render of Figure 1 are in `artifacts/sources/`. `manifest.json` is the authoritative source fingerprint.

Figure 1 is on PDF page 7. Its labels end at 2,250,000, while the curves continue one more equally spaced 250,000 interval. We therefore use **2,500,000 rounds as a figure-inferred horizon**, not an explicitly stated textual horizon. Short pilots do not reproduce that figure.

Section 5 specifies repeated shuffled CoverType streams, 94 binary features, seven class actions, ten runs, and circular label changes every 500,000 rounds. It uses a 15-configuration bank spanning five hidden widths and three learning rates. Algorithms 1–3 use partial feedback; Algorithm 2 updates the played action's network in all configurations. The reported offline comparator's accuracy is 93%.

## Implementation interpretations

| Decision | Source location / ambiguity | Adopted interpretation | Verification |
|---|---|---|---|
| Action updated | Eq. 1 and Algorithm 1 use inconsistent action marks | Only the sampled action's reward is available, so update that action | Unplayed-network invariance test |
| Propensity in NB2 shared updates | Eq. 1 imported into Algorithm 2 without a full conditional-policy derivation | Use the actual selected model's conditional action propensity, shared across all updated configurations | Enumerated expected-gradient test |
| Model correction | EXP3 Eq. 3 | Model-level reward divided by the cached pre-update model probability; distinct from action propensity | Numerical selector update test |
| Network loss | Quadratic error, normalization unspecified | Half squared error with plain SGD | Analytical/PyTorch gradient comparison |
| Biases | Not unambiguously described; connection count does not list them | No biases by default | Explicit resolved config |
| Ties | Unspecified | Lowest action index wins the greedy argmax | Deterministic toy test |
| NeuralBandit3 attribution | Algorithm 3 requests updating each action's EXP3 vector | Credit the observed joint-policy reward to each action selector's sampled model using its cached model probability | Must match algorithm implementation note and tests |
| Quantile ties | Equal-frequency binning cannot split equal values as a function of context | Preserve five bins; tied boundaries send equal values to the upper bin, potentially leaving empty bins | Fixed-94-dimension/tie tests |
| Initial order | Shuffle and random start, exact seed procedure unspecified | One seeded shuffle and independent seeded starting offset; repeat without reshuffling | Wraparound and paired-world tests |
| Historical regret | Offline classifier identity/predictions unavailable | Report perfect-label mistakes separately; any 0.93 reference is an explicitly approximate published-accuracy comparator | Metric-name checks |

Conditional propensity justification: given the selected model and current context, sum the sampled-action weighted gradient over that model's action distribution. The sampling probability cancels for every action. This remains valid for each network configuration receiving the shared observation. Dividing by an unplayed configuration's hypothetical probability would not cancel the actual sampling distribution.

NB3 caveat: crediting all action selectors optimizes their contributions to the joint decision's reward; it does not reveal rewards for unplayed actions. A played-selector-only alternative must carry a distinct method identifier. The original presentation is too terse to establish every implementation detail uniquely, so disclose this choice in the paper.

## Data tracks

Official data: [UCI CoverType](https://archive.ics.uci.edu/dataset/31/covertype), downloaded from its public ZIP. The prepared cache records raw archive and array checksums. Source labels `1..7` map to actions `0..6`.

- **Reference:** fit cut points on all contexts. This is an explicit transductive choice; the exact historical fit scope is unspecified. Shuffle all rows, begin at a seeded offset, and wrap around the same order. Circular drift increments labels modulo seven at the first changed zero-based round.
- **Extension:** a fixed, seeded 10% calibration partition fits preprocessing and is excluded from the stream. Partition membership is independent of evaluation seed; shuffle and offset vary by stream seed. Changing calibration fraction/seed creates a different preprocessing manifest.

CoverType gradual drift is deliberately not implemented as arbitrary interpolated labels. Use the synthetic gradual family, whose expected reward process is defined mathematically.

## Synthetic design, separate from reproduction

Contexts are independent Uniform[-1,1] coordinates. Expected rewards are sigmoids of action-specific linear terms plus optional sine and interaction terms. Parameters and potential Bernoulli rewards are generated from separate seed domains. Abrupt worlds change parameters, gradual worlds interpolate logits over a declared width, and irregular worlds sample private dwell times. Optional label-permutation drift rotates the action logits of one fixed reward function.

The stationary linear case supplies a simple sanity check. Alternating nonlinear scale offers an experiment in varying model demands; it does not guarantee committee-ranking changes. Diagnose those rankings rather than assuming them.

All private parameters, exact change boundaries, partition hashes, quantile cut points, context hashes, and potential-reward hashes are retained in evaluator manifests. The learner receives none of them.

## Claims gate

“Original NB2 implementation” requires passing numerical and information-boundary tests with all deviations recorded. “NeuralBandit2 reproduction” additionally requires the reference-length NB2 runs and a defensible metric comparison. “Reproduction of the original main comparison” also requires the historical comparator methods under the declared protocol. A smoke run, a short CoverType demonstration, and the downloaded source PDF do not meet those gates.

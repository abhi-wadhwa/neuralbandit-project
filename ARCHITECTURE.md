# NeuralBandit with Forgetting: architecture and implementation brief

**Status:** historical implementation brief for the first version. The repository is implemented and tested; this document preserves the original forgetting hypothesis and assignment boundaries. Follow [the README](README.md), [v2 results](docs/methodology_v2_results.md), and [v3 investigation](docs/v3_results.md) for current behavior and executed evidence. The full source-paper reproduction and manuscript remain outstanding.

**Project owner:** Abhi Wadhwa
**Deliverables:** reproducible Python project, experiment artifacts, and evidence for a 6–8-page ACM Web Conference course paper.
**Starting point:** the October proposal to reproduce NeuralBandit2 and discount only its EXP3 model selector.
**Working title:** *Forgetting at the Selector: Adaptation in Neural Contextual Bandits*.

## 1. Assignment to the implementer

Build and validate the system described here. First reproduce the original method, then test whether discounting historical evidence in the model selector improves adaptation. Keep the neural architecture, network updates, model bank, and action exploration identical in the primary original-versus-extension comparison.

Do not start with paper prose or a large experiment sweep. Complete the correctness tests and pilot first. Deliver actual run artifacts, including failures and negative results. A method that does not beat the original is a valid result; an unsupported improvement claim is not.

### Research question and hypotheses

**Question:** When does forgetting at the model-selection layer improve adaptation in neural contextual bandits?

- **H1:** Discounting improves reward and reduces post-change regret when the relative usefulness of committee members changes.
- **H2:** The benefit is smaller when neural-network relearning, rather than selector inertia, is the main bottleneck.
- **H3:** Aggressive forgetting can hurt stationary performance; there is a measurable stability/adaptation tradeoff.

The contribution is an evaluated extension of a neural method. Do not claim to have invented discounting or restarting, or assume that an improvement is established before running experiments.

### Scope

Required: original NeuralBandit2, discounted selector, selector-only resets, uniform selector, fixed NeuralBandit1, contextual baselines, CoverType, controlled synthetic streams, ablations, statistical analysis, and reproducible commands.

The complete reproduction track must additionally cover NeuralBandit3 and the original comparison methods. Until that track is finished, describe the work as a **NeuralBandit2 reproduction**, not a reproduction of all original results.

Do not add LLMs, a new neural architecture, replay buffers, adaptive discount schedules, or a web app to the first version. They would introduce extra explanations for any performance change.

## 2. Evidence and reproduction contract

Read [the original paper](https://arxiv.org/pdf/1409.8191), especially Algorithms 1–3 and Section 5. Save its version and checksum in the source manifest. The source contains notation ambiguities; maintain `docs/reproduction_contract.md` with columns for source location, implementation interpretation, evidence, and deviation.

Reference settings extracted from the paper:

| Component | Reference setting |
|---|---|
| Reward models | Separate one-hidden-layer network per action; sigmoid activations and quadratic error |
| Network training | Online, selected-action feedback with inverse action-probability correction |
| NeuralBandit2 | EXP3 selects a configuration; the played action's network is updated in every configuration |
| Committee | Hidden widths `{1,5,25,50,100}` crossed with learning rates `{0.01,0.1,1}`: 15 configurations |
| Exploration | Action exploration `0.005`; model exploration `0.1` |
| Initialization | Connection weights uniform in `(-0.5,0.5)` |
| Dataset | Shuffled Forest CoverType, 7 actions; binary context encoding produces 94 features |
| Continuous features | Five equal-frequency bins per feature |
| Stream | Repeat dataset; random starting position per run |
| Drift | Circular label permutation every 500,000 rounds |
| Replications | 10 runs |
| Historical comparison | Banditron, LinUCB, contextual Thompson sampling, NeuralBandit2, NeuralBandit3 |
| Reported regret reference | Offline classifier reported at 93% accuracy |

Resolve and document these details before claiming fidelity:

1. Sampled action versus greedy action in the importance-weighted update: only the sampled action has observed reward.
2. Which behavior propensity is used when updating all committee members.
3. Bias parameters, exact loss scaling, tie-breaking, preprocessing fit scope, and initial randomization.
4. NeuralBandit3's action-specific selectors and which EXP3 weights receive which feedback. Do not silently replace it with generic ensemble averaging.
5. Original figure horizon and insufficiently specified baseline hyperparameters. Inspect the figure and record the horizon rather than inferring it from this document.

Defaults where the source is unclear: no biases, loss `0.5*(prediction-reward)^2`, deterministic smallest-index argmax, plain SGD without momentum. These are **implementation choices requiring disclosure**, not verified additional claims about the source. Evaluate plausible alternatives in a small sensitivity check if they materially affect reproduction.

Separate two experiment tracks:

- **Reference reproduction:** preserve the source protocol as closely as documented, including repeated data. Clearly identify any transductive preprocessing and approximate comparison to published figures.
- **Extension evaluation:** preprocessing learned on a disjoint calibration partition or generated analytically; separate tuning and evaluation stream seeds. This supports the new claim without silently changing the reference experiment.

## 3. Algorithm specification

### 3.1 Notation and committee

- `K`: number of actions; `M`: number of network configurations.
- `f[m,a](x)`: predicted reward from configuration `m`, action `a`.
- `epsilon_action`: action exploration rate.
- `gamma_model`: model exploration rate.
- `eta_model = gamma_model / M`: reference selector learning rate.
- `network_lr[m]`: network learning rate. Keep this distinct from the discount factor.
- `ell[m]`: model log weight, initially zero.
- `discount = lambda` in `(0,1]`: history retention, with `1` recovering the original selector.

Each configuration contains `K` independent networks. Do not share a trunk or parameters in the reference implementation.

### 3.2 Decision before observing reward

```text
q = (1 - gamma_model) * softmax(ell) + gamma_model / M
m = sample(q)
greedy_action = argmax_a f[m,a](x)
p = epsilon_action / K for every action
p[greedy_action] += 1 - epsilon_action
a = sample(p)
```

Cache the **pre-update** `q[m]`, `p[a]`, chosen configuration, action, context, and round token. Use stable float64 log-weight arithmetic; network parameters may use float32.

### 3.3 Network update after observing only `r(a)`

For every configuration `j`, update only network `(j,a)` by one SGD step on:

```text
loss_j = 0.5 * (f[j,a](x) - r)**2 / p_behavior
p_behavior = p[a] from the actually selected configuration m
```

This spec uses the **conditional behavior propensity given the sampled configuration**. Conditional on that configuration, the action importance weighting is unbiased for the corresponding full-action gradient. It is the same denominator for all `j`; do not substitute the probability under each unplayed model. Do not multiply it by `q[m]`. The selector uses its own model-level correction separately.

An alternative is the marginal action propensity summed over models. That is a different variance choice and requires a separately named experiment; do not mix the two conventions inside the primary comparison.

The denominator is a cached scalar, not a differentiable function of current parameters. Reward zero still causes a network update. Unplayed action networks remain unchanged.

Do not add clipping, Adam, minibatching across successive rounds, replay, or extra epochs to the faithful baseline. Abort and record nonfinite updates. If numerical stabilization changes the algorithm, implement and label it as a separate variant applied consistently to both sides of the comparison.

### 3.4 Original and discounted selectors

For **all** models, after observing the round's reward:

```text
reward_estimate[j] = r * indicator(j == m) / q[m]
ell[j] = discount * ell[j] + eta_model * reward_estimate[j]
ell -= max(ell)  # harmless common shift; prevents numerical overflow
```

- Original NeuralBandit2: `discount=1`.
- Proposed method: fixed `discount<1`, selected on tuning streams.
- Discount all model log weights every round, including when `r=0`.
- Multiplying every ordinary weight by a common decay factor does **not** implement forgetting; normalization cancels that factor.
- For an interpretable tuning parameter, use half-life `H`: `discount=2**(-1/H)`; represent no forgetting explicitly as `discount=1`.
- Initial pilot grid: half-lives `{250,1000,5000,20000}` plus no forgetting. These are project choices, not paper parameters.

Implement original and discounted versions with one selector class and configuration switch. This makes the `discount=1` equivalence test exact.

### 3.5 Comparison methods

| Method | Purpose | Required behavior |
|---|---|---|
| Original NB2 | Main comparator | Reference selector and shared committee implementation |
| Discounted NB2 | Proposed method | Change only log-weight retention |
| Reset NB2 | Forgetting control | Reset selector log weights on a fixed periodic schedule; retain networks |
| Uniform selector | Is selection helping? | Sample configurations uniformly; keep the same committee updates |
| Fixed NB1 | Is the committee needed? | One configuration selected using tuning data only |
| LinUCB | Standard contextual baseline | Explicit regularization/exploration settings and selected-action updates |
| Discounted LinUCB | Nonstationary contextual baseline | Follow a cited published implementation/equation set; do not improvise covariance corrections |
| NeuralBandit3 | Original committee comparator | Implement after the Algorithm 3 ambiguity audit |
| Banditron and linear CTS | Complete historical reproduction | Follow cited reference algorithms and document unspecified choices |

Add one modern neural comparator, preferably NeuralUCB, to the extension results when the profiled compute budget permits. If it cannot be run adequately, state that limitation and avoid claims of superiority to modern neural bandits.

Periodic reset intervals are tuned independently of evaluation change points. Do not give any learner an oracle reset signal. A scheduled restart of the selector is a useful Rexp3-inspired control, but standard Rexp3 theory does not automatically apply to co-trained neural experts.

## 4. Software architecture

### Stack and performance strategy

Use Python 3.12, PyTorch, NumPy, SciPy, scikit-learn for dataset/preprocessing utilities, pandas for analysis, Matplotlib for figures, PyYAML, and pytest. Supply `pyproject.toml` and a resolved `uv.lock`; record the actual supported dependency versions used. No external experiment-tracking service is required.

CPU is the default: tiny sequential networks can be slower on GPU. Start with the simplest correct implementation. Profile before optimizing. Vectorize networks/configurations within one round, or independent runs, only after comparison against a scalar reference. Never batch future online rounds into one learning step.

### Repository layout

```text
neuralbandit-project/
  ARCHITECTURE.md
  README.md
  pyproject.toml
  uv.lock
  .gitignore
  configs/
    smoke.yaml
    pilot.yaml
    tune.yaml
    reference.yaml
    evaluation.yaml
    ablations.yaml
  src/neuralbandit/
    cli.py
    config.py
    rng.py
    data/
      covtype.py
      preprocessing.py
      manifests.py
    environments/
      base.py
      covtype_stream.py
      synthetic.py
    agents/
      base.py
      committee.py
      selectors.py
      neuralbandit.py
      linucb.py
      discounted_linucb.py
      historical.py
    runner.py
    checkpoint.py
    metrics.py
    analysis/
      aggregate.py
      statistics.py
      plots.py
      tables.py
  tests/
  docs/
    reproduction_contract.md
    experiment_protocol.md
    deviations.md
    compute_profile.md
    results_summary.md
  data/                    # ignored except manifests and download instructions
  runs/                    # ignored raw outputs; selected artifacts packaged separately
  artifacts/               # generated figures/tables/manifests
  paper/                   # ACM source, bibliography, generated result inputs
```

### Interfaces and information boundary

```python
@dataclass(frozen=True)
class Decision:
    action: int
    model: int | None
    action_propensity: float
    model_propensity: float | None
    token: int

class Agent(Protocol):
    def act(self, context: np.ndarray) -> Decision: ...
    def observe(self, token: int, reward: float) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
```

`act` caches context and pre-update quantities privately; `observe` consumes its token exactly once. Enforce one outstanding decision per agent in the initial synchronous runner.

The environment owns labels, potential rewards, expected rewards, and change schedules. The runner supplies the agent only context and the selected action's scalar reward. An evaluator receives a separate privileged record **after the decision** for metrics and plots. Diagnostic evaluation must not change learner parameters, learner RNG, or actions. No full label, regime ID, future sample, or unchosen reward may enter the agent API.

Round order:

```text
environment emits context
agent acts and caches propensities
environment reveals chosen reward
evaluator records pre-update diagnostics and metrics
agent observes chosen reward and updates
runner logs/checkpoints as configured
```

## 5. Data and environments

### CoverType

Acquire the official UCI Forest CoverType data through a documented downloader, such as scikit-learn's dataset interface. Cache the raw data, download URL, feature schema, row count, and SHA-256 checksum. Validate seven labels and map them to actions `0..6` without changing class identities accidentally.

Use the reference feature transformation specified in Section 2. Record quantile cut points, duplicate-bin handling, feature ordering, shuffle permutation, start offset, wraparound behavior, and preprocessing fit scope in manifests.

For extension evaluation, allocate a fixed disjoint calibration partition for feature preprocessing and exclude it from the evaluated stream. For the reference protocol, document exactly where cut points were fitted; do not silently present transductive reproduction preprocessing as deployment-safe preprocessing.

Reward is `1` when the selected action equals the current label, otherwise `0`. The environment, not the learner, applies label permutations. Repeated rows are acceptable in the reference track, but the report must not call that stream a held-out generalization test.

### Synthetic stream families

Use a fixed, documented bounded contextual reward generator: contexts from a specified distribution, action-specific nonlinear logits, and Bernoulli rewards with sigmoid expected values. Save coefficients and schedule seeds. Supply a small linear special case for implementation checks.

| Family | Design | Main use |
|---|---|---|
| Stationary | Fixed reward functions | Measure cost of forgetting |
| Abrupt | Piecewise changes in reward functions | Measure post-change adaptation |
| Gradual | Smooth interpolation between parameter regimes | Test sensitivity to drift speed |
| Irregular | Unannounced changes with seeded variable dwell times | Avoid tuning to a fixed schedule |

Include both label permutations and changes in nonlinear complexity/noise. Permutations alone may preserve the ranking of network configurations. On tuning streams, verify whether useful committee members actually change; report when they do not. Freeze generator settings before final evaluation, and publish the tuning rationale rather than selecting only scenarios favorable to the extension.

Pre-generate potential rewards independently of agent behavior, or use a stateless seed keyed by `(environment_seed, round, action)`. Matching seeds must create the same contexts, latent regimes, and potential rewards across methods even when actions differ.

## 6. Experiment protocol

### Staged execution

| Stage | Suggested size | Exit condition |
|---|---|---|
| Smoke | 1,000 rounds, 2 configurations, 2 seeds, synthetic linear stream | Finite outputs; deterministic rerun; no leakage |
| Pilot | 20,000 rounds, full committee, original/discounted/reset/uniform, 3 seeds | Stable training; informative diagnostics; runtime estimate |
| Tuning | Separate seed set; 100,000-round streams; 3 seeds per candidate | Freeze hyperparameters and selection rule |
| Extension evaluation | 200,000 rounds; 10 untouched seeds per method/environment | Complete artifacts and paired comparisons |
| Full reference | Source-matched horizon/protocol; 10 runs per required method | Fidelity report and historical comparison |

These round counts are planning defaults, not claimed completed work. A 200,000-round stream cannot test the reference's 500,000-round drift schedule. Use explicitly named shorter synthetic schedules for pilots; do not relabel them as faithful reference experiments.

Preflight must expand the full run matrix and report run count, total rounds, disk estimate, and projected runtime based on the measured pilot. Make the reference horizon an explicitly required value resolved from the source audit. Refuse a purported full-reference run with an unresolved horizon.

### Seeds and tuning

- Separate named seed sets, for example tuning `{10,11,12}` and evaluation `{100,...,109}`.
- Derive independent environment, initialization, action, selector, and diagnostic RNG streams from the root seed.
- Pair environments and initial committee weights across original/discounted/reset/uniform methods. Their subsequent learned states may diverge because their actions diverge.
- Use at most 12 candidate configurations per tunable method, each evaluated on the same three tuning seeds. Report actual trial counts and runtime; unused budget need not be consumed.
- Select one global discount half-life using mean normalized tuning reward across the declared mixture of drift families. Do not choose a different winner per final test seed or post-hoc per test family.
- Give reset controls and contextual baselines comparable tuning opportunities. Record fixed configurations, search spaces, selection scores, and excluded failures.
- Freeze a `selection.json` with config hashes before final evaluation.

### Metrics and comparators

1. **Cumulative reward** and mean reward over the evaluation horizon.
2. **Synthetic pseudo-regret:** `sum_t(max_a mu[t,a] - mu[t,chosen])`, computed only by the evaluator.
3. **CoverType perfect-label regret:** `sum_t(1-reward[t])`, explicitly named; this equals mistakes and is not the historical offline-classifier comparator.
4. **Historical comparator:** if reproducing a curve relative to an offline classifier, evaluate and identify that classifier. If using `0.93*T - cumulative_reward` solely as an approximate published-accuracy reference, label it an approximation, not an evaluated oracle or an exact reproduced regret curve. It can be negative.
5. **Post-change regret:** fixed first-5,000-round regret after each synthetic change, with overlap handled explicitly. Aggregate events within a seed first.
6. **Operational recovery time:** for equal-difficulty abrupt regimes, compute the mean reward in the 5,000 rounds before change; recovery is the first post-change nonoverlapping 1,000-round window reaching that value minus `0.02`, sustained for three windows. Timestamp recovery at the end of the confirming third window. Censor at the next change or run end; report recovered fraction and censoring. This is a diagnostic, not a universal convergence definition. Use regret instead when regime difficulty changes.
7. Runtime, rounds/second, peak resident memory, and hardware/software metadata.

Do not compare raw regret across reward scales or use the word regret without naming its benchmark.

### Statistics

Report per-seed values, mean, and 95% paired-bootstrap intervals for original-versus-extension reward differences, resampling whole seeds. Do not treat rounds or windows as independent replicates. For multiple drift events, aggregate within each seed before bootstrapping.

Declare one primary comparison in `experiment_protocol.md`: final cumulative reward difference on the preregistered irregular-drift synthetic family. Treat other environments and metrics as secondary analyses; avoid selecting the most favorable result as the headline. Report effect sizes and uncertainty even when an interval crosses zero.

## 7. Diagnostics and ablations

Required ablations:

- `discount=1` versus the selected discount: exactly isolate forgetting.
- Discount half-life sensitivity, including stationary performance.
- Original versus uniform selector versus periodic selector resets.
- Fixed single-network configuration versus committee.
- A small committee versus all 15 configurations, with compute reported.

Required diagnostic plots:

- Selector probabilities and entropy versus time, with evaluator-only change markers.
- Cumulative reward/regret curves with variability across seeds.
- Post-change regret and censored recovery summaries.
- Network predictive performance around changes, measured from pre-update predictions.
- Runtime versus reward and half-life sensitivity.

For diagnosing stale networks, the evaluator may score each candidate's greedy action against hidden expected rewards or labels. This measures the current bank along the learner's actual trajectory. It does **not** measure what each expert would have learned if it had acted alone; label it accordingly. Do not feed diagnostic scores back into training or tuning on evaluation runs.

If all networks remain inaccurate after a change, discounting cannot manufacture a good expert. If rankings do not change, record that as a limit of the proposed mechanism. These are useful findings, not reasons to remove runs.

## 8. Logging, checkpoints, and reproducibility

Every run gets an immutable ID from `(config_hash, seed, code_revision)` and a dedicated directory:

```text
runs/<run_id>/
  config.resolved.yaml
  manifest.json
  metrics.csv
  diagnostics.npz
  summary.json
  checkpoint.pt
  stdout.log
```

The manifest records source revision and dirty diff/hash, package versions, machine/CPU/GPU, thread count, all RNG seeds, data/preprocessing hashes, wall-clock timestamps, horizon, algorithm identity, and deviation flags. Record failures explicitly rather than silently dropping them.

Keep full per-round traces for smoke tests. For long runs, retain exact cumulative counters and log summaries every 1,000 rounds, plus configured diagnostic samples. Final summaries must not approximate totals from downsampled plots.

Checkpoints include all networks, selector state, stream position, RNG states, metric accumulators, and completed observation token. Save atomically after a complete round. Resumption must not repeat or skip an update. Do not overwrite a completed run; `--resume` requires matching hashes.

Deliver a CPU lockfile/environment, a small offline synthetic example, dataset download instructions, and scripts that regenerate tables and figures from logged results. Avoid making a GPU or paid API a hidden requirement. Keep raw datasets and large runs out of Git; package the selected result artifacts with checksums.

## 9. Required CLI and configuration

The assignee must implement these commands; they do not exist merely because this document lists them. `uv` must be installed before setup.

```powershell
# From the repository root: create environment and run correctness checks.
uv sync --frozen
uv run pytest -q

# Offline synthetic end-to-end check, then dataset download.
uv run neuralbandit run --config configs/smoke.yaml --output runs/smoke
uv run neuralbandit data prepare --dataset covtype --output data/covtype

# Inspect cost before long experiments.
uv run neuralbandit run --config configs/pilot.yaml --output runs/pilot
uv run neuralbandit preflight --config configs/evaluation.yaml --profile runs/pilot

# Tune on the declared tuning seed set and freeze the chosen settings.
uv run neuralbandit tune --config configs/tune.yaml --output runs/tuning
uv run neuralbandit freeze --input runs/tuning --output artifacts/selection.json

# Main experiments and ablations; --jobs controls independent runs only.
uv run neuralbandit sweep --config configs/evaluation.yaml --selection artifacts/selection.json --jobs 2 --output runs/evaluation
uv run neuralbandit sweep --config configs/ablations.yaml --selection artifacts/selection.json --jobs 2 --output runs/ablations
uv run neuralbandit sweep --config configs/reference.yaml --jobs 2 --output runs/reference

# Generate the evidence package. Report fails if required runs are missing.
uv run neuralbandit report --evaluation runs/evaluation --ablations runs/ablations --reference runs/reference --output artifacts/report
uv run neuralbandit verify --report artifacts/report
```

Provide equivalent commands with standard virtualenv/pip for users without `uv`. On Windows, protect multiprocessing entry points, default to one numerical-library thread per worker, and cap workers by available RAM.

Illustrative single-method pilot configuration; all fields must be validated, with unknown fields rejected:

```yaml
schema_version: 1
experiment: pilot_discounted
track: extension
seeds: [10, 11, 12]
horizon: 20000
device: cpu
threads_per_worker: 1
environment:
  name: synthetic
  family: abrupt
  context_dim: 20
  num_actions: 7
  change_rounds: [5000, 10000, 15000]  # evaluator/environment only
  reward: bernoulli_nonlinear
agent:
  name: neuralbandit2
  action_exploration: 0.005
  committee:
    hidden_sizes: [1, 5, 25, 50, 100]
    learning_rates: [0.01, 0.1, 1.0]
    activation: sigmoid
    bias: false
    loss: half_squared_error
    optimizer: sgd
  selector:
    kind: discounted_exp3
    model_exploration: 0.1
    learning_rate: gamma_over_num_models
    half_life_rounds: 1000
  importance_weighting: conditional_behavior
logging:
  interval: 1000
  checkpoint_interval: 5000
  full_round_trace: false
```

Sweep files must expand explicit method/environment/seed combinations into validated resolved configs. The runner constructs the agent from the agent sub-config only, so hidden environment schedules are not passed to the learner.

## 10. Assignable work packages

Each package must return code, tests where specified, and a brief evidence note. Owners may be people or implementation agents; the dependencies determine execution order.

| ID | Work package | Depends on | Deliverable and acceptance |
|---|---|---|---|
| A0 | Source audit and protocol | None | Reproduction contract, ambiguity decisions, original figure horizon, source links; settings clearly separated from project choices |
| A1 | Repository and interfaces | A0 | Installable CLI, validated configs, RNG streams, token-based agent interface, offline smoke environment |
| A2 | Data and stream generators | A1 | Cached CoverType and manifests; stationary/abrupt/gradual/irregular streams; identical potential rewards across methods |
| A3 | Scalar original method | A1 | NB1, NB2, shared committee; hand-calculated updates and probability tests pass |
| A4 | Extension and selector controls | A3 | Discounted/reset/uniform selectors; no-forgetting identity test passes |
| A5 | Contextual and historical baselines | A0, A2, A3 | LinUCB, discounted LinUCB, NB3, Banditron, CTS; cited equations and toy-environment sanity checks |
| A6 | Runner, checkpoints, analysis | A1–A4 | Deterministic rerun/resume, correct metrics, paired intervals, leakage tests, automated report |
| A7 | Pilot and performance audit | A2–A6 | Measured throughput/memory, numerical-stability report, expanded compute estimate; optimized kernels match scalar reference |
| A8 | Tuning, reference, evaluation, ablations | A7 | Frozen selections, complete declared run matrix, raw artifacts, failures accounted for, tables/figures generated from logs |
| A9 | Research handoff | A8 | Results summary, limitations, method pseudocode, reproducibility checklist, ACM paper inputs and presentation/demo outline |

A5 and parts of A6 can proceed independently once their interfaces are stable. Do not integrate competing implementations by renaming an approximate method to the reference method.

### Required tests and acceptance gates

1. Probabilities sum to one and respect both exploration floors.
2. A tiny numerical example matches the EXP3 and discounted log-weight updates.
3. `discount=1` produces identical actions, network weights, selector probabilities, and metrics to the original under identical seeds.
4. Zero reward decays all selector log-weight differences under discounting and still updates the selected-action reward models.
5. Every committee member's played-action network is updated; unplayed-action networks are unchanged. Use a nonsaturated test fixture with nonzero gradients.
6. Enumerating actions on a tiny fixed example verifies that inverse-propensity gradients recover the full-action gradient in expectation, with the actual behavior denominator.
7. The token API rejects missing, duplicated, stale, and mismatched observations.
8. Changing hidden labels/potential rewards for unselected actions cannot affect the current update. Diagnostics on/off leave the agent trace identical.
9. Paired methods see identical exogenous contexts and potential rewards despite choosing different actions.
10. Continuous run equals checkpoint/resume on the same CPU environment. Tolerances for any accelerated backend are explicit.
11. Synthetic regret and CoverType mistake counts agree with manually computed toy traces; historical comparator is kept separate.
12. Data checks cover dimensions, bin edge handling, label mapping, shuffled start positions, dataset wraparound, and exact change boundaries.
13. Reports fail on incomplete required runs, nonfinite values, mismatched schemas/data hashes, mixed horizons, or mixed regret definitions.

These are scientific-correctness tests, not a coverage target. Test the failure modes that could invalidate the paper.

## 11. Research artifacts and completion criteria

The final artifact package must include:

- README with installation, smoke run, data preparation, full experiment commands, expected runtime from measured hardware, and interpretation of output files.
- Frozen source/config/data manifests, dependency lock, selected checkpoints, per-seed summaries, and raw data sufficient to regenerate each reported table.
- Main original-versus-discounted comparison, historical reproduction comparison, drift diagnostics, ablations, and compute comparison.
- `docs/results_summary.md` stating which hypotheses were supported, unsupported, or unresolved, with links to exact runs.
- Limitations: one real dataset unless expanded, artificial drift, repeated-data reference protocol, co-adapting experts, numerical instability, comparator strength, and tuning sensitivity as applicable.
- An ACM-format paper outline allocating approximately 1 page to introduction/related work, 1 to reproduction/method, 1 to protocol, 2–3 to results/ablations, and 1 to discussion/conclusion. Verify the course's treatment of references within the 6–8-page limit.
- A presentation/demo outline showing problem, original method, limitation, extension, evidence, and a short offline code walkthrough.

**Ready to run:** clean installation, correctness tests, smoke run, data preparation, pilot, and preflight all pass.

**Ready to write results:** selections frozen, all claimed comparisons executed, statistical analysis complete, and every figure traceable to run artifacts.

**Ready to submit:** actual 6–8-page compiled ACM paper, reproducible repository, and all required artifacts are reviewed. This architecture file alone satisfies none of those completion claims.

## 12. Sources and attribution

- Allesiardo, Féraud, and Bouneffouf, [A Neural Networks Committee for the Contextual Bandit Problem](https://arxiv.org/abs/1409.8191). Original algorithms and reference experiment settings.
- Besbes, Gur, and Zeevi, [Stochastic Multi-Armed-Bandit Problem with Non-stationary Rewards](https://proceedings.neurips.cc/paper_files/paper/2014/file/91ba7292e5388b90b58d0b839a7f19ec-Paper.pdf). Prior work on restarted EXP3; motivation for a restart control, not a ready-made guarantee for this neural extension.
- Russac, Vernade, and Cappé, [Weighted Linear Bandits for Non-Stationary Environments](https://arxiv.org/abs/1909.09146). Reference for the discounted linear contextual baseline.
- [Earlier project proposal](https://docs.google.com/document/d/1sZ9Sl-g-aojUB_affKYuNOHycCG4NalnRNQJpGPh76s/edit). Project-specific hypothesis and initial scope.

Before adding any modern neural baseline, audit its primary paper and implementation, record their versions/licenses, and cite the exact method used.

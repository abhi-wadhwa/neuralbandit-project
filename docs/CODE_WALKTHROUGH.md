# Five-minute code walkthrough

Use the final presentation's demo slide with this guide. Run from the repository root after installing the locked environment.

```sh
uv run --frozen python presentation/demo.py
```

The command creates a fresh timestamped output, executes six 1,000-round runs, verifies the selected-feedback trace, and prints the report and CSV paths. Methods are matched NB2, full fifteen-member UNW, and compact three-rate UNW, on two demonstration seeds. These short runs illustrate execution; their rankings are not research results.

1. Open [`demo_config.yaml`](../presentation/demo_config.yaml). Show the three variants. NB2 uses `conditional_behavior`; both extensions use `none`. The compact committee fixes width 25 with three learning rates. Exploration and EXP3 remain explicit.
2. Open [`neuralbandit.py`](../src/neuralbandit/agents/neuralbandit.py). Follow `act` to model sampling and epsilon-greedy selection. Follow `observe` to the chosen-action propensity and network weighting rule. The selector receives the sampled member's observed reward.
3. Open [`committee.py`](../src/neuralbandit/agents/committee.py). Follow `gradients` and `update`: sigmoid forward pass, half-squared-error derivative, action-specific update. All members train their network for the one played action. UNW changes the multiplier and preserves the information boundary.
4. Open [`runner.py`](../src/neuralbandit/runner.py). Show `agent.act(context)`, environment evaluation, and `agent.observe(token, reward)`. Hidden means and unchosen potential outcomes compute regret only inside the evaluator. Independent streams separate environment generation, initialization, actions and model selection.
5. Open the printed `report/results.md` and linked `trace.csv`. Inspect action, chosen reward, conditional/marginal probabilities, `network_update_propensity`, and `network_update_scale`. For UNW the scale-to-update-propensity ratio is one. Compare NB2's inverse conditional weight. Finish with `reproduction.json` and `report/integrity.json` to show what was checked.

For research results, open [`paired_comparisons.csv`](../artifacts/extension_v4_analysis/paired_comparisons.csv). Each row records comparator, candidate, task, paired seed effects, bootstrap interval, sign p-value and secondary correction. Point out the changing-CoverType counterexample and the unsuccessful compact-committee superiority rule.

If the demo cannot run during the talk, use [`DEMO_BACKUP.md`](../presentation/DEMO_BACKUP.md). December 8 validation records a successful fresh rehearsal, including six runs / 6,000 trace rounds. The main paper's 1,300 scientific runs are separate.

"""Write the fixed, untuned mechanism study and a short execution check."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
base = {
    "schema_version": 1,
    "experiment": "methodology_v2_fixed_mechanism_study",
    "track": "pilot",
    "seeds": list(range(2000, 2010)),
    "horizon": 20000,
    "device": "cpu",
    "threads_per_worker": 1,
    "environment": {
        "name": "synthetic",
        "family": "stationary",
        "context_dim": 20,
        "num_actions": 7,
        "reward": "bernoulli_nonlinear",
        "irregular_min_dwell": 4000,
        "irregular_max_dwell": 7000,
    },
    "environments": [
        {"label": "synthetic_stationary", "family": "stationary"},
        {"label": "synthetic_irregular", "family": "irregular"},
        {
            "label": "synthetic_permutation",
            "family": "abrupt",
            "drift_mode": "label_permutation",
            "change_rounds": [7000, 14000],
        },
    ],
    "agent": {
        "name": "neuralbandit2",
        "action_exploration": 0.005,
        "committee": {"hidden_sizes": [1, 5, 25, 50, 100], "learning_rates": [0.01, 0.1, 1.0]},
        "selector": {"kind": "exp3", "model_exploration": 0.1},
    },
    "logging": {
        "interval": 100,
        "checkpoint_interval": 5000,
        "full_round_trace": False,
        "diagnostics": True,
    },
}
variants = [
    ("nb2_original", {}),
    ("nb2_discounted", {"selector": {"kind": "discounted_exp3", "half_life_rounds": 1000}}),
    ("nb2_uniform", {"selector": {"kind": "uniform"}}),
    ("nb2_marginal", {"importance_weighting": "marginal_behavior"}),
    ("nb2_shared", {"selector_feedback": "shared_action"}),
    (
        "nb2_marginal_shared",
        {"importance_weighting": "marginal_behavior", "selector_feedback": "shared_action"},
    ),
    (
        "nb2_uniform_marginal",
        {"importance_weighting": "marginal_behavior", "selector": {"kind": "uniform"}},
    ),
    ("linucb", {"name": "linucb", "alpha": 1.0, "fit_intercept": True}),
]
base["variants"] = [{"label": label, "overrides": {"agent": agent}} for label, agent in variants]
(ROOT / "configs/methodology_v2.yaml").write_text(
    yaml.safe_dump(base, sort_keys=False), encoding="utf-8"
)
smoke = deepcopy(base)
smoke.update(experiment="methodology_v2_smoke", track="smoke", seeds=[1900], horizon=1000)
smoke["environments"] = [{"label": "synthetic_stationary", "family": "stationary"}]
(ROOT / "configs/methodology_v2_smoke.yaml").write_text(
    yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8"
)

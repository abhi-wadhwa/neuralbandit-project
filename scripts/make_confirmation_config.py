"""Materialize the final locked short-horizon confirmation cohort."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
config = yaml.safe_load((ROOT / "configs/sensitivity_v2.yaml").read_text())
selected = next(v for v in config["variants"] if v["label"] == "nb2_original_e05_lr01")
config["agent"]["action_exploration"] = selected["overrides"]["agent"]["action_exploration"]
config["agent"]["committee"]["learning_rates"] = deepcopy(
    selected["overrides"]["agent"]["committee"]["learning_rates"]
)
config.update(experiment="methodology_v2_locked_short_confirmation", seeds=list(range(3000, 3020)))
config["variants"] = [
    {"label": label, "overrides": {"agent": agent}}
    for label, agent in [
        ("nb2_original", {}),
        ("nb2_marginal", {"importance_weighting": "marginal_behavior"}),
        (
            "nb2_marginal_shared",
            {"importance_weighting": "marginal_behavior", "selector_feedback": "shared_action"},
        ),
        ("linucb", {"name": "linucb", "alpha": 1.0, "fit_intercept": True}),
    ]
]
(ROOT / "configs/confirmation_v2.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n"
)

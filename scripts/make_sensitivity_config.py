"""Generate a fixed exploratory sensitivity grid, not a selected final model."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
config = yaml.safe_load((ROOT / "configs/methodology_v2.yaml").read_text())
config.update(
    experiment="methodology_v2_exploration_rate_sensitivity", seeds=list(range(2010, 2020))
)
config["environments"] = config["environments"][:2]
config["variants"] = []
for suffix, epsilon, multiplier in [
    ("", 0.005, 1),
    ("_e05", 0.05, 1),
    ("_lr01", 0.005, 0.1),
    ("_e05_lr01", 0.05, 0.1),
]:
    for label, extension in [("nb2_original", False), ("nb2_marginal_shared", True)]:
        agent = {
            "action_exploration": epsilon,
            "committee": {"learning_rates": [x * multiplier for x in [0.01, 0.1, 1.0]]},
        }
        if extension:
            agent.update(
                importance_weighting="marginal_behavior", selector_feedback="shared_action"
            )
        config["variants"].append(
            {"label": label + suffix, "overrides": {"agent": deepcopy(agent)}}
        )
config["variants"].append(
    {
        "label": "linucb",
        "overrides": {
            "agent": {
                "name": "linucb",
                "alpha": 1.0,
                "fit_intercept": True,
            }
        },
    }
)
(ROOT / "configs/sensitivity_v2.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n"
)

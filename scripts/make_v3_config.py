"""Materialize the predeclared finite version-3 learning development matrix."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
config = yaml.safe_load((ROOT / "configs/confirmation_v2.yaml").read_text())
config.update(experiment="v3_learning_development", seeds=list(range(5000, 5010)))
config["agent"]["committee"].update(
    hidden_bias=False, output_bias=False, bias_initialization="zero",
    loss="half_squared_error", loss_scale=1.0, track_update_norms=True,
)
config["agent"]["selector_feedback"] = "selected_model"
config["variants"] = [{"label": "v2_marginal", "overrides": {
    "agent": {"importance_weighting": "marginal_behavior"}}}]
for weighting, mode in [("normalized", "normalized_marginal"), ("unweighted", "none")]:
    for loss, loss_name, scale in [
        ("mse", "half_squared_error", 1.0),
        ("bce", "binary_cross_entropy", 0.25),
    ]:
        for hidden in [False, True]:
            agent = {"importance_weighting": mode, "committee": {
                "loss": loss_name, "loss_scale": scale, "hidden_bias": hidden}}
            config["variants"].append({
                "label": f"{weighting}_{loss}" + ("_hidden" if hidden else ""),
                "overrides": {"agent": deepcopy(agent)},
            })
config["variants"].append({"label": "linucb", "overrides": {"agent": {
    "name": "linucb", "alpha": 1.0, "fit_intercept": True}}})
(ROOT / "configs/development_v3.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False), encoding="utf-8", newline="\n"
)

"""Bounded resource profile, using separate seeds from the declared V4 comparison."""

from pathlib import Path

import yaml

from neuralbandit.config import resolve_configs
from neuralbandit.runner import execute_sweep

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    cfg = yaml.safe_load((ROOT / "configs/confirmation_v3.yaml").read_text())
    cfg.update(experiment="extension_v4_profile", track="extension", seeds=[8990], horizon=5000)
    cfg["environment"] = dict(name="covtype", data_dir="data/covtype", family="stationary")
    cfg.pop("environments")
    cfg["logging"] = dict(
        interval=500, checkpoint_interval=5000, diagnostics=True, full_round_trace=False
    )
    cfg["variants"] = [
        dict(
            label="nb2_original",
            overrides=dict(agent=dict(importance_weighting="conditional_behavior")),
        ),
        dict(label="unweighted_mse", overrides=dict(agent=dict(importance_weighting="none"))),
    ]
    path = ROOT / "configs/extension_v4_profile.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    values = execute_sweep(
        resolve_configs(path), ROOT / "runs/extension_v4_profile", 1, False, None
    )
    print(values)

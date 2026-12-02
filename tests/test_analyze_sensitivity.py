"""Setting identification and paired contrast checks without observing study results."""

import importlib.util
import sys
from pathlib import Path

import pytest

from neuralbandit.config import resolve_configs
from neuralbandit.runner import execute_sweep

ROOT = Path(__file__).parents[1]
# The CLI imports its neighboring analyzer; preload that exact file for this test.
spec = importlib.util.spec_from_file_location(
    "analyze_methodology_study", ROOT / "scripts/analyze_methodology_study.py"
)
dependency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dependency)
sys.modules.setdefault("analyze_methodology_study", dependency)
spec = importlib.util.spec_from_file_location(
    "sensitivity_analysis", ROOT / "scripts/analyze_sensitivity.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_declared_configs_resolve_to_eight_matched_neural_cells():
    configs = resolve_configs(ROOT / "configs/sensitivity_v2.yaml")
    cells = {
        analysis.identify_setting(c["agent"]) for c in configs if c["agent"]["name"] != "linucb"
    }
    assert cells == {
        (method, eps, lr)
        for method in ("original", "combined")
        for eps in (0.005, 0.05)
        for lr in (0.1, 1.0)
    }


def test_settings_use_numeric_config_not_label_suffix():
    config = resolve_configs(ROOT / "configs/sensitivity_v2.yaml")[0]
    agent = config["agent"]
    agent["label"] = "irrelevant"
    agent["committee"]["learning_rates"] = [0.001, 0.010000000000000002, 0.1]
    assert analysis.identify_setting(agent) == ("original", 0.005, 0.1)
    agent["committee"]["learning_rates"] = [0.001, 0.1, 0.1]
    with pytest.raises(ValueError, match="multiplier"):
        analysis.identify_setting(agent)


def test_contrast_preserves_seed_pairing_and_missing_ci_for_single_seed():
    result = analysis.summarize_contrast(
        {"contrast": "fixture"}, {12: 3.0, 10: -1.0, 11: 2.0}, "regret"
    )
    assert result["seeds"] == "10;11;12"
    assert result["seed_benefits"] == "-1.0;2.0;3.0"
    assert result["wins"] == 2 and result["losses"] == 1
    assert result["mean_benefit"] == pytest.approx(4 / 3)
    one = analysis.summarize_contrast({}, {10: 2.0}, "reward")
    assert one["ci_low"] is None and one["ci_high"] is None


def test_full_factorial_smoke_wiring_including_linear_benchmark(tmp_path):
    configs = resolve_configs(ROOT / "configs/sensitivity_v2.yaml")
    configs = [
        c
        for c in configs
        if c["seeds"] == [2010] and c["environment"]["label"] == "synthetic_stationary"
    ]
    for config in configs:
        config["experiment"] = "unit_test_sensitivity_wiring"
        config["track"] = "smoke"
        config["seeds"] = [1900]
        config["horizon"] = 4
        config["logging"]["interval"] = 1
        config["logging"]["checkpoint_interval"] = 4
    execute_sweep(configs, tmp_path / "runs")
    result = analysis.analyze([tmp_path / "runs"], tmp_path / "analysis")
    assert result["n_runs"] == 9
    assert len(result["cell_means"]) == 8
    assert len(result["benchmark_means"]) == 1
    assert result["endpoint_holm_family_size"] == 20
    assert all(c["ci_low"] is None for c in result["contrasts"])
    assert result["evidence"] == "exploratory_sensitivity_not_confirmation"

"""Estimator and strict rich-diagnostic contract checks for standalone analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neuralbandit.analysis.diagnostics import committee_diagnostics

spec = importlib.util.spec_from_file_location(
    "methodology_analysis", Path(__file__).parents[1] / "scripts/analyze_methodology_study.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_holm_is_monotone_in_sorted_p_values_and_keeps_input_order():
    assert analysis.holm_adjust([0.04, 0.001, 0.02]) == pytest.approx([0.04, 0.003, 0.04])
    assert analysis.holm_adjust([1.0, 1.0]) == [1.0, 1.0]
    assert analysis.holm_adjust([]) == []


def test_early_cost_has_larger_normalized_cumulative_regret_auc():
    early = analysis.curve_metrics([0, 1, 1, 1], [1, 0, 0, 0])
    late = analysis.curve_metrics([1, 1, 1, 0], [0, 0, 0, 1])
    assert early["regret"] == late["regret"] == 1
    assert early["cumulative_regret_auc_normalized"] == 0.25
    assert late["cumulative_regret_auc_normalized"] == 0.0625
    assert early["first_quarter_reward_rate"] == 0
    assert early["last_quarter_reward_rate"] == 1


def rich_fixture():
    one = committee_diagnostics(
        np.array([[0.8, 0.2], [0.1, 0.9]]), np.array([0.4, 0.6]), np.array([0.7, 0.3]), 0.1
    )
    data = {k: np.stack([v, v]) for k, v in one.items()}
    data["model_probabilities"] = np.array([[0.4, 0.6], [0.4, 0.6]])
    data["rounds"] = np.array([0, 100])
    return data


def test_rich_diagnostics_accept_valid_decomposition_and_reject_tampering():
    data = rich_fixture()
    analysis.validate_rich(data)
    data["selector_opportunity_gap"][0] += 0.1
    with pytest.raises(ValueError, match="decomposition"):
        analysis.validate_rich(data)


def test_rich_diagnostics_reject_false_calibration_values():
    data = rich_fixture()
    data["model_brier_excess"][0, 0] += 0.1
    with pytest.raises(ValueError, match="Brier excess"):
        analysis.validate_rich(data)


def test_exact_sign_ties_excluded_and_ten_identical_signs():
    assert analysis.exact_sign_p([1] * 10) == 2 / 1024
    assert analysis.exact_sign_p([-1, -1, 0]) == 0.5


def test_factorial_interaction_uses_improvement_direction_for_each_metric():
    # Individual regret gains 20 + 10, combined gain 50 => interaction +20.
    assert analysis.factorial_interaction(100, 80, 90, 50, "regret") == 20
    # Individual reward gains 20 + 10, combined gain 50 => interaction +20.
    assert analysis.factorial_interaction(100, 120, 110, 150, "reward") == 20
    assert analysis.factorial_interaction(100, 80, 90, 70, "regret") == 0

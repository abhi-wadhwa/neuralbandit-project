import numpy as np
import pytest

from neuralbandit.analysis.diagnostics import committee_diagnostics


def test_exact_decomposition_and_importance_second_moments():
    pred = np.array([[0.8, 0.2, 0.1], [0.1, 0.9, 0.2]])
    q, mu, eps = np.array([0.3, 0.7]), np.array([0.7, 0.5, 0.9]), 0.1
    d = committee_diagnostics(pred, q, mu, eps)
    pi = np.array([[1 - eps + eps / 3, eps / 3, eps / 3], [eps / 3, 1 - eps + eps / 3, eps / 3]])
    # Enumerate joint model/action outcomes rather than restating the reduction.
    joint = q[:, None] * pi
    conditional = np.sum(joint * (1 / pi) ** 2)
    marginal = np.sum(joint * (1 / (q @ pi))[None, :] ** 2)
    assert d["conditional_ips_second_moment"] == pytest.approx(conditional)
    assert d["marginal_ips_second_moment"] == pytest.approx(marginal)
    assert marginal < conditional
    assert d["policy_expected_regret"] == pytest.approx(
        d["bank_approximation_gap"] + d["selector_opportunity_gap"] + d["exploration_cost"]
    )
    assert d["weighted_action_disagreement"] == pytest.approx(0.42)


def test_unanimous_committee_cannot_reduce_propensity_variance():
    d = committee_diagnostics(np.array([[0.9, 0.1], [0.8, 0.2]]), [0.4, 0.6], [0.2, 0.8], 0.005)
    assert d["ips_second_moment_ratio"] == pytest.approx(1)
    assert d["weighted_action_disagreement"] == 0
    assert d["selector_opportunity_gap"] == pytest.approx(0)
    assert d["exploration_cost"] < 0  # Exploration helps an incorrect unanimous bank.


def test_calibration_distinguishes_noise_from_model_error():
    mu = np.array([0.1, 0.8])
    d = committee_diagnostics(mu[None, :], [1.0], mu, 0.1)
    assert d["model_brier_excess"][0] == 0
    assert d["model_expected_brier"][0] == pytest.approx(np.mean(mu * (1 - mu)))

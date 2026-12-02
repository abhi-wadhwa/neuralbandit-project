"""Evaluator-only, pre-update committee diagnostics on a single observed context.

These quantities use hidden expected rewards and must never cross into training.
Snapshot averages are descriptive; whole independent seeds remain replicates.
"""

from __future__ import annotations

import numpy as np


def committee_diagnostics(predictions, probabilities, expected_rewards, epsilon):
    predictions = np.asarray(predictions, dtype=float)
    q = np.asarray(probabilities, dtype=float)
    mu = np.asarray(expected_rewards, dtype=float)
    if (
        predictions.ndim != 2
        or q.shape != (predictions.shape[0],)
        or mu.shape != (predictions.shape[1],)
        or not np.isfinite(predictions).all()
        or np.any((predictions < 0) | (predictions > 1))
        or not np.isfinite(mu).all()
        or np.any((mu < 0) | (mu > 1))
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or not np.isclose(q.sum(), 1)
        or not 0 < epsilon <= 1
    ):
        raise ValueError("invalid committee diagnostics inputs")
    models, actions = predictions.shape
    greedy = predictions.argmax(axis=1)
    policies = np.full((models, actions), epsilon / actions)
    policies[np.arange(models), greedy] += 1 - epsilon
    mixture = q @ policies
    votes = np.bincount(greedy, weights=q, minlength=actions)
    greedy_values = mu[greedy]
    weighted_greedy = float(q @ greedy_values)
    oracle = float(mu.max())
    best_bank = float(greedy_values.max())
    bank_gap = oracle - best_bank
    selector_gap = best_bank - weighted_greedy
    exploration_cost = epsilon * (weighted_greedy - float(mu.mean()))
    # E[W^2 | context, history] for the scalar inverse propensity multiplier.
    # Gradient variances also depend on action-specific gradient magnitudes.
    conditional_second = float(q @ np.sum(1 / policies, axis=1))
    marginal_second = float(np.sum(1 / mixture))
    clipped = np.clip(predictions, 1e-12, 1 - 1e-12)
    return {
        "predictions": predictions.copy(),
        "expected_rewards": mu.copy(),
        "greedy_actions": greedy,
        "marginal_action_probabilities": mixture,
        "effective_model_count": float(1 / np.sum(q**2)),
        "maximum_model_probability": float(q.max()),
        "weighted_action_disagreement": float(1 - np.sum(votes**2)),
        "distinct_greedy_actions": int(np.unique(greedy).size),
        "model_brier_excess": np.mean((predictions - mu[None, :]) ** 2, axis=1),
        "model_expected_brier": np.mean(
            mu[None, :] * (1 - predictions) ** 2 + (1 - mu[None, :]) * predictions**2,
            axis=1,
        ),
        "model_expected_log_loss": np.mean(
            -mu[None, :] * np.log(clipped) - (1 - mu[None, :]) * np.log1p(-clipped), axis=1
        ),
        "model_saturation_fraction": np.mean(
            (predictions < 1e-6) | (predictions > 1 - 1e-6), axis=1
        ),
        "conditional_ips_second_moment": conditional_second,
        "marginal_ips_second_moment": marginal_second,
        "ips_second_moment_ratio": marginal_second / conditional_second,
        "bank_approximation_gap": bank_gap,
        "selector_opportunity_gap": selector_gap,
        "exploration_cost": exploration_cost,
        "policy_expected_regret": oracle - float(mixture @ mu),
        "oracle_expected_reward": oracle,
        "uniform_expected_reward": float(mu.mean()),
    }

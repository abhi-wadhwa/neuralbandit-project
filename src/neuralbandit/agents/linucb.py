"""Disjoint LinUCB and linear Gaussian Thompson sampling.

Li et al., arXiv:1003.0146, Algorithm 1. Thompson sampling uses the
disjoint/block-feature adaptation of Agrawal and Goyal, arXiv:1209.3352.
"""

from __future__ import annotations

import copy

import numpy as np

from .base import Decision, TokenAgent, checked_array


class LinearAgent(TokenAgent):
    def __init__(self, config: dict, context_dim: int, num_actions: int, seed: int):
        super().__init__(context_dim, num_actions, seed)
        self.config = copy.deepcopy(config)
        self.fit_intercept = config.get("fit_intercept", False)
        if not isinstance(self.fit_intercept, bool):
            raise TypeError("fit_intercept must be boolean")
        self.feature_dim = context_dim + int(self.fit_intercept)
        self.name = config.get("name", "linucb")
        self.regularization = float(config.get("regularization", 1.0))
        self.alpha = float(config.get("alpha", 1.0))
        self.v = float(config.get("v", 1.0))
        if not np.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("regularization must be finite and positive")
        if not np.isfinite(self.alpha) or self.alpha < 0 or not np.isfinite(self.v) or self.v <= 0:
            raise ValueError("alpha must be nonnegative and v positive, both finite")
        self.inv_cov = np.repeat(
            (np.eye(self.feature_dim) / self.regularization)[None], num_actions, axis=0
        )
        self.b = np.zeros((num_actions, self.feature_dim))
        is_cts = self.name in {"linear_cts", "cts", "linear_thompson"}
        self.implementation_metadata = {
            "source": "https://arxiv.org/abs/1209.3352"
            if is_cts
            else "https://arxiv.org/abs/1003.0146",
            "method_label": "Linear CTS (disjoint, fixed v)"
            if is_cts
            else "LinUCB (disjoint, fixed alpha)",
            "action_propensity_kind": "conditional on latent posterior sample; NOT marginal IPS"
            if is_cts
            else "deterministic",
            "parameter_dtype": "float64",
            "fit_intercept": self.fit_intercept,
            "source_choices": [
                "disjoint action features",
                "tuned constant exploration coefficient",
                "ridge-regularized appended constant feature"
                if self.fit_intercept
                else "no intercept unless present in supplied context",
            ],
        }

    def _features(self, context: np.ndarray) -> np.ndarray:
        return np.append(context, 1.0) if self.fit_intercept else context

    def _moments(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        projections = np.einsum("kij,j->ki", self.inv_cov, x, optimize=False)
        variances = np.einsum("ki,i->k", projections, x, optimize=False)
        if variances.min() < -1e-10:
            raise FloatingPointError("linear covariance lost positive semidefiniteness")
        means = np.einsum("ki,ki->k", projections, self.b, optimize=False)
        return means, np.maximum(variances, 0.0)

    def act(self, context: np.ndarray) -> Decision:
        x = self._before_act(context)
        means, variances = self._moments(self._features(x))
        if self.name in {"linear_cts", "cts", "linear_thompson"}:
            # For disjoint Gaussian posteriors, these scalar draws exactly match
            # projecting an independent parameter sample for each arm onto x.
            scores = means + self.v * np.sqrt(variances) * self.action_rng.standard_normal(
                self.num_actions
            )
        else:
            scores = means + self.alpha * np.sqrt(variances)
        return self._issue(x, int(scores.argmax()), 1.0)

    def observe(self, token: int, reward: float) -> None:
        cache = self._observation(token, reward)
        a, x = cache["decision"].action, self._features(cache["context"])
        z = self.inv_cov[a] @ x
        self.inv_cov[a] -= np.outer(z, z) / (1.0 + x @ z)
        self.inv_cov[a] = 0.5 * (self.inv_cov[a] + self.inv_cov[a].T)
        self.b[a] += float(reward) * x
        if not np.isfinite(self.b[a]).all() or not np.isfinite(self.inv_cov[a]).all():
            raise FloatingPointError("nonfinite linear state")
        self.pending = None

    def diagnostics(self, context: np.ndarray) -> dict:
        means, variances = self._moments(self._features(self._context(context)))
        return {
            "predictions": means[None],
            "model_probabilities": np.ones(1),
            "prediction_variances": variances,
            "propensity_kind": "conditional_on_posterior_draw"
            if self.name in {"linear_cts", "cts", "linear_thompson"}
            else "deterministic",
        }

    def state_dict(self) -> dict:
        return {
            "base": self._base_state(),
            "config": copy.deepcopy(self.config),
            "inv_cov": self.inv_cov.copy(),
            "b": self.b.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config:
            raise ValueError("linear checkpoint configuration mismatch")
        self.inv_cov = checked_array(state["inv_cov"], self.inv_cov.shape)
        self.b = checked_array(state["b"], self.b.shape)
        self._load_base(state["base"])

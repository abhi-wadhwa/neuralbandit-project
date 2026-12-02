"""D-LinUCB covariance recursion from Russac et al., arXiv:1909.09146.

Block-diagonal/disjoint action features; explicit practical fixed bonus multiplier.
The two design matrices discount at different rates. Omitting the second design
matrix yields a different uncertainty estimator and is not done here.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.linalg import solve

from .base import Decision, TokenAgent, checked_array


class DiscountedLinUCB(TokenAgent):
    def __init__(self, config: dict, context_dim: int, num_actions: int, seed: int):
        super().__init__(context_dim, num_actions, seed)
        self.config = copy.deepcopy(config)
        self.fit_intercept = config.get("fit_intercept", False)
        if not isinstance(self.fit_intercept, bool):
            raise TypeError("fit_intercept must be boolean")
        self.feature_dim = context_dim + int(self.fit_intercept)
        self.regularization = float(config.get("regularization", 1.0))
        self.alpha = float(config.get("alpha", 1.0))
        self.discount = float(config.get("discount", 0.99))
        if not np.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("regularization must be finite and positive")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if not np.isfinite(self.discount) or not 0 < self.discount <= 1:
            raise ValueError("linear discount must be in (0,1]")
        self.identity = np.eye(self.feature_dim) * self.regularization
        self.V = np.repeat(self.identity[None], num_actions, axis=0)
        self.V2 = self.V.copy()
        self.b = np.zeros((num_actions, self.feature_dim))
        self.implementation_metadata = {
            "source": "https://arxiv.org/abs/1909.09146",
            "method_label": "D-LinUCB (fixed alpha)",
            "source_choices": [
                "disjoint/block action features",
                "tuned fixed alpha instead of theoretical confidence radius",
            ],
            "covariance": "V discounts at g; V2 discounts at g^2; both replenish ridge; V^-1 V2 V^-1 uncertainty",
            "parameter_dtype": "float64",
            "action_propensity_kind": "deterministic",
            "fit_intercept": self.fit_intercept,
            "intercept": "ridge-regularized appended constant feature"
            if self.fit_intercept
            else "none",
        }

    def _features(self, context: np.ndarray) -> np.ndarray:
        return np.append(context, 1.0) if self.fit_intercept else context

    def _moments(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # This exact SPD solve is deliberately preferred to an incorrect cheap
        # Sherman--Morrison update that ignores regularization replenishment.
        z = np.stack([solve(v, x, assume_a="pos", check_finite=False) for v in self.V])
        mean = np.einsum("ki,ki->k", z, self.b, optimize=False)
        variance = np.einsum("ki,kij,kj->k", z, self.V2, z, optimize=False)
        if (
            not np.isfinite(mean).all()
            or not np.isfinite(variance).all()
            or variance.min() < -1e-10
        ):
            raise FloatingPointError("nonfinite or indefinite discounted linear uncertainty")
        return mean, np.maximum(variance, 0.0)

    def act(self, context: np.ndarray) -> Decision:
        x = self._before_act(context)
        means, variances = self._moments(self._features(x))
        return self._issue(x, int((means + self.alpha * np.sqrt(variances)).argmax()), 1.0)

    def observe(self, token: int, reward: float) -> None:
        cache = self._observation(token, reward)
        a, x, g = cache["decision"].action, self._features(cache["context"]), self.discount
        self.V *= g
        self.V += (1 - g) * self.identity[None]
        self.V2 *= g * g
        self.V2 += (1 - g * g) * self.identity[None]
        self.b *= g
        xx = np.outer(x, x)
        self.V[a] += xx
        self.V2[a] += xx
        self.b[a] += float(reward) * x
        self.pending = None

    def diagnostics(self, context: np.ndarray) -> dict:
        means, variances = self._moments(self._features(self._context(context)))
        return {
            "predictions": means[None],
            "model_probabilities": np.ones(1),
            "prediction_variances": variances,
            "propensity_kind": "deterministic",
        }

    def state_dict(self) -> dict:
        return {
            "base": self._base_state(),
            "config": copy.deepcopy(self.config),
            "V": self.V.copy(),
            "V2": self.V2.copy(),
            "b": self.b.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config:
            raise ValueError("discounted linear checkpoint configuration mismatch")
        for name in ("V", "V2", "b"):
            setattr(self, name, checked_array(state[name], getattr(self, name).shape))
        self._load_base(state["base"])

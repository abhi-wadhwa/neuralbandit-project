"""Banditron from Kakade, Shalev-Shwartz and Tewari (ICML 2008)."""

from __future__ import annotations

import copy

import numpy as np

from .base import Decision, TokenAgent, checked_array


class Banditron(TokenAgent):
    def __init__(self, config: dict, context_dim: int, num_actions: int, seed: int):
        super().__init__(context_dim, num_actions, seed)
        self.config = copy.deepcopy(config)
        self.epsilon = float(config.get("action_exploration", 0.005))
        self.learning_rate = float(config.get("learning_rate", 1.0))
        if not np.isfinite(self.epsilon) or not 0 < self.epsilon <= 1:
            raise ValueError("action exploration must be in (0,1]")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        self.weights = np.zeros((num_actions, context_dim))
        self.implementation_metadata = {
            "source": "https://dept.stat.lsa.umich.edu/~tewaria/research/kakade08efficient.pdf",
            "method_label": "Banditron",
            "parameter_dtype": "float64",
            "action_propensity_kind": "marginal action probability",
            "update_scale": self.learning_rate,
            "source_update_scale": 1.0,
        }

    def act(self, context: np.ndarray) -> Decision:
        x = self._before_act(context)
        greedy = int((self.weights @ x).argmax())
        p = np.full(self.num_actions, self.epsilon / self.num_actions)
        p[greedy] += 1 - self.epsilon
        action = int(self.action_rng.choice(self.num_actions, p=p))
        return self._issue(x, action, p[action], greedy=greedy)

    def observe(self, token: int, reward: float) -> None:
        cache = self._observation(token, reward)
        if reward not in (0, 1):
            raise ValueError("Banditron requires binary correct/incorrect feedback")
        a, x, propensity = (
            cache["decision"].action,
            cache["context"],
            cache["decision"].action_propensity,
        )
        self.weights[a] += self.learning_rate * reward / propensity * x
        self.weights[cache["greedy"]] -= self.learning_rate * x
        if not np.isfinite(self.weights).all():
            raise FloatingPointError("nonfinite Banditron state")
        self.pending = None

    def diagnostics(self, context: np.ndarray) -> dict:
        return {
            "predictions": (self.weights @ self._context(context))[None],
            "model_probabilities": np.ones(1),
            "propensity_kind": "marginal_action",
        }

    def state_dict(self) -> dict:
        return {
            "base": self._base_state(),
            "config": copy.deepcopy(self.config),
            "weights": self.weights.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config:
            raise ValueError("Banditron checkpoint configuration mismatch")
        self.weights = checked_array(state["weights"], self.weights.shape)
        self._load_base(state["base"])

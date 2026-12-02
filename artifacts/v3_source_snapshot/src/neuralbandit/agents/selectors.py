"""EXP3 selectors implemented in shift-invariant log-weight coordinates."""

from __future__ import annotations

import numpy as np

from .base import checked_array


class Exp3Selector:
    def __init__(
        self,
        num_models: int,
        *,
        gamma: float = 0.1,
        discount: float = 1.0,
        kind: str = "exp3",
        reset_interval: int | None = None,
    ):
        if num_models < 1 or int(num_models) != num_models:
            raise ValueError("num_models must be a positive integer")
        if not np.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("model exploration must be in (0,1]")
        if not np.isfinite(discount) or not 0 < discount <= 1:
            raise ValueError("discount must be in (0,1]")
        if kind not in {"exp3", "discounted_exp3", "uniform", "reset_exp3"}:
            raise ValueError(f"unknown selector {kind}")
        if kind in {"exp3", "uniform", "reset_exp3"} and discount != 1:
            raise ValueError("discounting requires kind=discounted_exp3")
        if kind == "reset_exp3" and (
            isinstance(reset_interval, bool)
            or not isinstance(reset_interval, int)
            or reset_interval < 1
        ):
            raise ValueError("reset_exp3 requires positive integer reset_interval")
        self.num_models, self.gamma = int(num_models), float(gamma)
        self.discount, self.kind, self.reset_interval = float(discount), kind, reset_interval
        self.eta = self.gamma / self.num_models
        self.log_weights = np.zeros(self.num_models, dtype=np.float64)
        self.rounds = 0

    def probabilities(self) -> np.ndarray:
        if self.kind == "uniform":
            return np.full(self.num_models, 1.0 / self.num_models)
        weights = np.exp(self.log_weights - self.log_weights.max())
        return (1 - self.gamma) * weights / weights.sum() + self.gamma / self.num_models

    def update(self, model: int, reward: float, propensity: float) -> None:
        if not 0 <= model < self.num_models or not np.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("invalid model/reward")
        if not np.isfinite(propensity) or not 0 < propensity <= 1:
            raise ValueError("invalid pre-update model propensity")
        if self.kind != "uniform":
            self.log_weights *= self.discount
            self.log_weights[model] += self.eta * reward / propensity
            self.log_weights -= self.log_weights.max()
        self.rounds += 1
        # Reset after an interval's final update, before the next decision.
        if self.kind == "reset_exp3" and self.rounds % self.reset_interval == 0:
            self.log_weights.fill(0)
        if not np.isfinite(self.log_weights).all():
            raise FloatingPointError("nonfinite selector weights")

    def update_shared(
        self,
        reward: float,
        expert_action_probabilities: np.ndarray,
        marginal_action_propensity: float,
    ) -> None:
        """EXP4-style scores, using only advice and the one observed reward.

        Each score r*pi_m(a)/sum_j(q_j*pi_j(a)) is the conditional expectation
        of the sampled-model EXP3 score given the observed action and reward.
        """
        advice = np.asarray(expert_action_probabilities, dtype=np.float64)
        if advice.shape != (self.num_models,) or not np.isfinite(advice).all():
            raise ValueError("shared feedback advice must be finite with one value per model")
        if np.any(advice < 0) or np.any(advice > 1):
            raise ValueError("shared feedback advice must contain probabilities")
        if not np.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("shared feedback reward must be finite in [0,1]")
        if not np.isfinite(marginal_action_propensity) or not 0 < marginal_action_propensity <= 1:
            raise ValueError("shared feedback action propensity must be finite in (0,1]")
        expected = float(self.probabilities() @ advice)
        if not np.isclose(marginal_action_propensity, expected, rtol=1e-12, atol=1e-15):
            raise ValueError("shared feedback propensity disagrees with current selector mixture")
        scores = reward * advice / marginal_action_propensity
        if self.kind != "uniform":
            self.log_weights *= self.discount
            self.log_weights += self.eta * scores
            self.log_weights -= self.log_weights.max()
        self.rounds += 1
        if self.kind == "reset_exp3" and self.rounds % self.reset_interval == 0:
            self.log_weights.fill(0)
        if not np.isfinite(self.log_weights).all():
            raise FloatingPointError("nonfinite selector weights")

    def state_dict(self) -> dict:
        return {
            "num_models": self.num_models,
            "gamma": self.gamma,
            "discount": self.discount,
            "kind": self.kind,
            "reset_interval": self.reset_interval,
            "rounds": self.rounds,
            "log_weights": self.log_weights.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        for key in ("num_models", "gamma", "discount", "kind", "reset_interval"):
            if state[key] != getattr(self, key):
                raise ValueError(f"selector checkpoint {key} mismatch")
        self.log_weights = checked_array(state["log_weights"], (self.num_models,))
        self.rounds = int(state["rounds"])


def selector_from_config(num_models: int, config: dict) -> Exp3Selector:
    kind = config.get("kind", "exp3")
    gamma = config.get("model_exploration", 0.1)
    if "half_life_rounds" in config and config["half_life_rounds"] is not None:
        if "discount" in config and config["discount"] is not None:
            raise ValueError("specify half-life or discount, not both")
        half_life = float(config["half_life_rounds"])
        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError("half-life must be finite and positive")
        discount = 2.0 ** (-1.0 / half_life)
    else:
        discount = float(config.get("discount", 1.0))
    if config.get("learning_rate", "gamma_over_num_models") != "gamma_over_num_models":
        raise ValueError("reference selector learning_rate must be gamma_over_num_models")
    return Exp3Selector(
        num_models,
        gamma=gamma,
        discount=discount,
        kind=kind,
        reset_interval=config.get("reset_interval"),
    )

"""Independent sigmoid reward networks, grouped by width within an online round.

Analytic gradients match half-square-loss backpropagation; no optimizer momentum,
clipping, parameter sharing, future-round batching, or implicit extra epochs.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.special import expit

from .base import checked_array


class Committee:
    def __init__(self, context_dim: int, num_actions: int, config: dict, rng: np.random.Generator):
        if config.get("activation", "sigmoid") != "sigmoid":
            raise ValueError("reference committee requires sigmoid activation")
        if config.get("loss", "half_squared_error") != "half_squared_error":
            raise ValueError("reference committee requires half_squared_error")
        if config.get("optimizer", "sgd") != "sgd":
            raise ValueError("reference committee requires plain SGD")
        if config.get("dtype", "float64") != "float64":
            raise ValueError("this reference implementation uses float64")
        self.context_dim, self.num_actions = int(context_dim), int(num_actions)
        self.bias = bool(config.get("bias", False))
        widths = config.get("hidden_sizes", [1, 5, 25, 50, 100])
        rates = config.get("learning_rates", [0.01, 0.1, 1.0])
        if (
            not widths
            or not rates
            or any(isinstance(h, bool) or int(h) != h or h < 1 for h in widths)
        ):
            raise ValueError("hidden sizes and learning rates must be nonempty and valid")
        if any(not np.isfinite(lr) or lr <= 0 for lr in rates):
            raise ValueError("network learning rates must be finite and positive")
        self.config = copy.deepcopy(config)
        self.model_specs = [(int(h), float(lr)) for h in widths for lr in rates]
        self.num_models = len(self.model_specs)
        self.groups: list[dict] = []
        self.model_locations: list[tuple[int, int]] = []
        for h in widths:
            n = len(rates)
            group = {
                "width": int(h),
                "rates": np.asarray(rates, dtype=np.float64),
                "w1": np.empty((n, num_actions, context_dim, h)),
                "w2": np.empty((n, num_actions, h)),
                "b1": np.zeros((n, num_actions, h)),
                "b2": np.zeros((n, num_actions)),
            }
            for j in range(n):
                # Model-local draw order stays the same across selector variants.
                group["w1"][j] = rng.uniform(-0.5, 0.5, (num_actions, context_dim, h))
                group["w2"][j] = rng.uniform(-0.5, 0.5, (num_actions, h))
                if self.bias:
                    group["b1"][j] = rng.uniform(-0.5, 0.5, (num_actions, h))
                    group["b2"][j] = rng.uniform(-0.5, 0.5, num_actions)
                self.model_locations.append((len(self.groups), j))
            self.groups.append(group)

    def predict_model(self, model: int, x: np.ndarray) -> np.ndarray:
        gidx, j = self.model_locations[model]
        g = self.groups[gidx]
        hidden = expit(np.einsum("d,kdh->kh", x, g["w1"][j], optimize=False) + g["b1"][j])
        return expit(np.einsum("kh,kh->k", hidden, g["w2"][j], optimize=False) + g["b2"][j])

    def predict_all(self, x: np.ndarray) -> np.ndarray:
        outputs = []
        for g in self.groups:
            h = expit(np.einsum("d,mkdh->mkh", x, g["w1"], optimize=False) + g["b1"])
            outputs.append(expit(np.einsum("mkh,mkh->mk", h, g["w2"], optimize=False) + g["b2"]))
        return np.concatenate(outputs, axis=0)

    def gradients(self, x: np.ndarray, action: int, reward: float, propensity: float) -> list[dict]:
        if not np.isfinite(propensity) or not 0 < propensity <= 1:
            raise ValueError("action propensity must be finite in (0,1]")
        result = []
        for g in self.groups:
            w1, w2 = g["w1"][:, action], g["w2"][:, action]
            h = expit(np.einsum("d,mdh->mh", x, w1, optimize=False) + g["b1"][:, action])
            pred = expit(np.einsum("mh,mh->m", h, w2, optimize=False) + g["b2"][:, action])
            delta2 = (pred - reward) * pred * (1 - pred) / propensity
            delta1 = delta2[:, None] * w2 * h * (1 - h)
            result.append(
                {
                    "w1": x[None, :, None] * delta1[:, None, :],
                    "w2": delta2[:, None] * h,
                    "b1": delta1,
                    "b2": delta2,
                }
            )
        return result

    def update(self, x: np.ndarray, action: int, reward: float, propensity: float) -> None:
        gradients = self.gradients(x, action, reward, propensity)
        with np.errstate(over="raise", invalid="raise"):
            for g, grad in zip(self.groups, gradients, strict=True):
                rates = g["rates"]
                g["w1"][:, action] -= rates[:, None, None] * grad["w1"]
                g["w2"][:, action] -= rates[:, None] * grad["w2"]
                if self.bias:
                    g["b1"][:, action] -= rates[:, None] * grad["b1"]
                    g["b2"][:, action] -= rates * grad["b2"]
                if not all(
                    np.isfinite(g[key][:, action]).all() for key in ("w1", "w2", "b1", "b2")
                ):
                    raise FloatingPointError("nonfinite network parameters (no clipping applied)")

    def state_dict(self) -> dict:
        return copy.deepcopy(
            {
                "model_specs": self.model_specs,
                "bias": self.bias,
                "context_dim": self.context_dim,
                "num_actions": self.num_actions,
                "groups": self.groups,
            }
        )

    def load_state_dict(self, state: dict) -> None:
        if (
            state["model_specs"] != self.model_specs
            or state["bias"] != self.bias
            or state["context_dim"] != self.context_dim
            or state["num_actions"] != self.num_actions
        ):
            raise ValueError("committee checkpoint architecture mismatch")
        if len(state["groups"]) != len(self.groups):
            raise ValueError("committee checkpoint group count mismatch")
        for g, source in zip(self.groups, state["groups"], strict=True):
            for key in ("w1", "w2", "b1", "b2", "rates"):
                g[key] = checked_array(source[key], g[key].shape)

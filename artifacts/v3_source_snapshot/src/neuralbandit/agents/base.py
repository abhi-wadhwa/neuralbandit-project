"""Strict selected-feedback agent API and checkpoint helpers."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Decision:
    action: int
    model: int | None
    action_propensity: float
    model_propensity: float | None
    token: int


class TokenAgent:
    """One pending decision, immutable input snapshot, independent random streams."""

    def __init__(self, context_dim: int, num_actions: int, seed: int):
        if isinstance(context_dim, bool) or int(context_dim) != context_dim or context_dim < 1:
            raise ValueError("context_dim must be a positive integer")
        if isinstance(num_actions, bool) or int(num_actions) != num_actions or num_actions < 2:
            raise ValueError("num_actions must be an integer >=2")
        self.context_dim, self.num_actions = int(context_dim), int(num_actions)
        streams = np.random.SeedSequence(seed).spawn(3)
        self.init_rng = np.random.default_rng(streams[0])
        self.action_rng = np.random.default_rng(streams[1])
        self.selector_rng = np.random.default_rng(streams[2])
        self.next_token = 0
        self.pending: dict[str, Any] | None = None

    def _context(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)
        if x.shape != (self.context_dim,) or not np.isfinite(x).all():
            raise ValueError(f"context must be a finite vector of shape ({self.context_dim},)")
        return x

    def _before_act(self, context: np.ndarray) -> np.ndarray:
        if self.pending is not None:
            raise RuntimeError("observe the outstanding decision before acting again")
        return self._context(context).copy()

    def _issue(
        self,
        context: np.ndarray,
        action: int,
        propensity: float,
        model: int | None = None,
        model_propensity: float | None = None,
        **extra: Any,
    ) -> Decision:
        decision = Decision(
            int(action),
            None if model is None else int(model),
            float(propensity),
            None if model_propensity is None else float(model_propensity),
            self.next_token,
        )
        self.pending = {"decision": decision, "context": context.copy(), **extra}
        self.next_token += 1
        return decision

    def _observation(self, token: int, reward: float) -> dict:
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
            raise TypeError("token must be an integer")
        if self.pending is None or token != self.pending["decision"].token:
            raise ValueError("missing, stale, duplicated, or mismatched observation token")
        if not np.isscalar(reward) or not np.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("reward must be finite and in [0,1]")
        return self.pending

    def _base_state(self) -> dict:
        return copy.deepcopy(
            {
                "version": 1,
                "class": type(self).__name__,
                "context_dim": self.context_dim,
                "num_actions": self.num_actions,
                "next_token": self.next_token,
                "pending": self.pending,
                "init_rng": self.init_rng.bit_generator.state,
                "action_rng": self.action_rng.bit_generator.state,
                "selector_rng": self.selector_rng.bit_generator.state,
            }
        )

    def _load_base(self, state: dict) -> None:
        if (
            state.get("version"),
            state.get("class"),
            state.get("context_dim"),
            state.get("num_actions"),
        ) != (1, type(self).__name__, self.context_dim, self.num_actions):
            raise ValueError("checkpoint agent identity/dimensions mismatch")
        self.next_token = int(state["next_token"])
        self.pending = copy.deepcopy(state["pending"])
        for name in ("init_rng", "action_rng", "selector_rng"):
            getattr(self, name).bit_generator.state = copy.deepcopy(state[name])


def checked_array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"checkpoint array must be finite with shape {shape}")
    return result.copy()

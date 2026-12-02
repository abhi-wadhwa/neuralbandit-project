"""Privileged evaluator records. Never pass these records to a learner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def readonly_copy(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class RoundData:
    context: np.ndarray
    potential_rewards: np.ndarray
    expected_rewards: np.ndarray
    regime_id: int
    is_change: bool

    def __post_init__(self) -> None:
        for name in ("context", "potential_rewards", "expected_rewards"):
            object.__setattr__(self, name, readonly_copy(getattr(self, name)))


class Environment(Protocol):
    context_dim: int
    num_actions: int
    horizon: int

    def round(self, t: int) -> RoundData: ...
    def manifest(self) -> dict: ...


def check_round(t: int, horizon: int) -> None:
    if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or not 0 <= t < horizon:
        raise ValueError(f"Round must be an integer in [0,{horizon})")


def change_schedule(config: dict, horizon: int, seed: int) -> np.ndarray:
    """Change indices are zero-based: round c is the first changed round."""
    family = config.get("family", "stationary")
    if family not in {"stationary", "abrupt", "gradual", "irregular"}:
        raise ValueError(f"Unknown stream family: {family}")
    if family == "stationary":
        if config.get("change_rounds"):
            raise ValueError("Stationary streams cannot specify changes")
        return np.array([], dtype=np.int64)
    if config.get("change_rounds") is not None:
        values = config["change_rounds"]
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values):
            raise ValueError("Change rounds must be integers")
        changes = np.asarray(values, dtype=np.int64)
        if (
            changes.ndim != 1
            or np.any(changes <= 0)
            or np.any(changes >= horizon)
            or np.any(np.diff(changes) <= 0)
        ):
            raise ValueError("Changes must be strictly increasing inside the run")
        return changes
    interval = config.get("drift_interval", max(1, horizon // 4))
    if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)) or interval < 1:
        raise ValueError("drift_interval must be a positive integer")
    if family == "irregular":
        low = config.get("irregular_min_dwell", max(1, interval // 2))
        high = config.get("irregular_max_dwell", max(low, 3 * interval // 2))
        if (
            any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (low, high))
            or low < 1
            or high < low
        ):
            raise ValueError("Invalid irregular dwell limits")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 771]))
        result = []
        t = int(rng.integers(low, high + 1))
        while t < horizon:
            result.append(t)
            t += int(rng.integers(low, high + 1))
        return np.asarray(result, dtype=np.int64)
    return np.arange(interval, horizon, interval, dtype=np.int64)

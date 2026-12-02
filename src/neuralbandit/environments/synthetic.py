"""Reproducible pre-generated contextual worlds with private potential outcomes."""

from __future__ import annotations

import copy

import numpy as np

from ..data.manifests import array_sha256, object_sha256
from .base import RoundData, change_schedule, check_round


class SyntheticEnvironment:
    def __init__(self, config: dict, horizon: int, seed: int, track: str = "extension"):
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon, self.seed = horizon, seed
        self.context_dim = config.get("context_dim", 20)
        self.num_actions = config.get("num_actions", 7)
        if (
            any(
                isinstance(v, bool) or not isinstance(v, int)
                for v in (self.context_dim, self.num_actions)
            )
            or self.context_dim < 1
            or self.num_actions < 2
        ):
            raise ValueError("Synthetic context_dim must be positive and num_actions >=2")
        self.family = config.get("family", "stationary")
        self.reward_kind = config.get("reward", "bernoulli_nonlinear")
        if self.reward_kind not in {"bernoulli_nonlinear", "bernoulli_linear"}:
            raise ValueError("Unsupported synthetic reward generator")
        self.changes = change_schedule(config, horizon, seed)
        self.drift_mode = config.get("drift_mode", "parameters")
        if self.drift_mode not in {"parameters", "label_permutation"}:
            raise ValueError("drift_mode must be parameters or label_permutation")
        width = config.get("gradual_width", max(1, horizon // 20))
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("gradual_width must be a positive integer")
        if (
            self.family == "gradual"
            and len(self.changes) > 1
            and np.any(np.diff(self.changes) < width)
        ):
            raise ValueError("Overlapping gradual transitions are not supported")
        self.gradual_width = width
        scale = float(config.get("nonlinear_scale", 1.5))
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("nonlinear_scale must be finite and nonnegative")
        rng_x = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        rng_r = np.random.default_rng(np.random.SeedSequence([seed, 102]))
        self._contexts = rng_x.uniform(-1, 1, (horizon, self.context_dim)).astype(np.float32)
        self._expected = np.empty((horizon, self.num_actions), dtype=np.float64)
        parameters = []
        for regime in range(len(self.changes) + 1):
            rng_p = np.random.default_rng(np.random.SeedSequence([seed, 103, regime]))
            parameters.append(
                {
                    "linear": rng_p.normal(size=(self.context_dim, self.num_actions)),
                    "nonlinear": rng_p.normal(size=(self.context_dim, self.num_actions)),
                    "interaction": rng_p.normal(size=self.num_actions),
                    "bias": rng_p.normal(scale=0.35, size=self.num_actions),
                    "complexity_scale": scale * (0.25 if regime % 2 == 0 else 1.0),
                }
            )
        self._parameters = parameters

        def logits(x: np.ndarray, regime: int) -> np.ndarray:
            p = parameters[0 if self.drift_mode == "label_permutation" else regime]
            z = x @ p["linear"] / np.sqrt(self.context_dim) + p["bias"]
            if self.reward_kind == "bernoulli_nonlinear":
                interaction = x[:, 0] * x[:, min(1, self.context_dim - 1)]
                z += p["complexity_scale"] * (
                    np.sin(3 * x) @ p["nonlinear"] / np.sqrt(self.context_dim)
                    + interaction[:, None] * p["interaction"]
                )
            if self.drift_mode == "label_permutation":
                z = np.roll(z, regime % self.num_actions, axis=1)
            return z

        boundaries = np.r_[0, self.changes, horizon]
        for regime in range(len(boundaries) - 1):
            begin, end = int(boundaries[regime]), int(boundaries[regime + 1])
            for a in range(begin, end, 16384):
                b = min(a + 16384, end)
                x = self._contexts[a:b].astype(np.float64)
                z = logits(x, regime)
                if self.family == "gradual" and regime > 0 and a < begin + width:
                    progress = np.minimum((np.arange(a, b) - begin + 1) / width, 1.0)
                    z = logits(x, regime - 1) * (1 - progress[:, None]) + z * progress[:, None]
                # Stable logistic without clipping the intended probability.
                self._expected[a:b] = np.exp(-np.logaddexp(0, -z))
        self._potential = (rng_r.random((horizon, self.num_actions)) < self._expected).astype(
            np.uint8
        )
        serialized_parameters = [
            {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in p.items()}
            for p in parameters
        ]
        self._manifest = {
            "schema_version": 1,
            "name": "synthetic",
            "family": self.family,
            "track": track,
            "seed": seed,
            "horizon": horizon,
            "context_dim": self.context_dim,
            "num_actions": self.num_actions,
            "context_distribution": "iid Uniform[-1,1] per coordinate, stored float32",
            "reward": self.reward_kind,
            "drift_mode": self.drift_mode,
            "change_rounds": self.changes.tolist(),
            "change_index_convention": "zero_based_first_changed_round",
            "gradual_width": width,
            "parameters": serialized_parameters,
            "parameters_sha256": object_sha256(serialized_parameters),
            "contexts_sha256": array_sha256(self._contexts),
            "expected_rewards_sha256": array_sha256(self._expected),
            "potential_rewards_sha256": array_sha256(self._potential),
            "regret_definition": "synthetic_expected_dynamic_oracle",
        }
        self._manifest["data_hash"] = object_sha256(
            {
                k: self._manifest[k]
                for k in ("contexts_sha256", "expected_rewards_sha256", "potential_rewards_sha256")
            }
        )
        self._manifest["preprocessing_sha256"] = object_sha256(
            {"preprocessing": "none_analytic_uniform_contexts"}
        )
        self._manifest["environment_sha256"] = object_sha256(self._manifest)

    def round(self, t: int) -> RoundData:
        check_round(t, self.horizon)
        regime = int(np.searchsorted(self.changes, t, side="right"))
        changed = regime > 0 and self.changes[regime - 1] == t
        return RoundData(
            self._contexts[t], self._potential[t], self._expected[t], regime, bool(changed)
        )

    def manifest(self) -> dict:
        return copy.deepcopy(self._manifest)

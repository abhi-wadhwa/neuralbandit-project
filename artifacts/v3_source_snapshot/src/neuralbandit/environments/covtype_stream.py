"""Indexed CoverType bandit streams with explicit calibration separation."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ..data.covtype import load_covtype
from ..data.manifests import array_sha256, object_sha256
from ..data.preprocessing import CoverTypeEncoder
from .base import RoundData, change_schedule, check_round


class CoverTypeEnvironment:
    context_dim = 94
    num_actions = 7

    def __init__(self, config: dict, horizon: int, seed: int, track: str = "extension"):
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if track not in {"reference", "extension", "smoke", "pilot", "tuning"}:
            raise ValueError("Unrecognized experiment track")
        if config.get("family", "stationary") == "gradual":
            raise ValueError(
                "Gradual drift is defined for synthetic streams, not deterministic CoverType labels"
            )
        if config.get("context_dim", 94) != 94 or config.get("num_actions", 7) != 7:
            raise ValueError("CoverType has 94 encoded features and 7 actions")
        self.horizon, self.seed = horizon, seed
        config = {"drift_interval": 500_000, **config}
        self.changes = change_schedule(config, horizon, seed)
        x, y, data_manifest = load_covtype(Path(config.get("data_dir", "data/covtype")))
        preprocessing_seed = config.get("preprocessing_seed", 2026)
        split_rng = np.random.default_rng(np.random.SeedSequence([preprocessing_seed, 201]))
        rows = np.arange(len(x))
        if track != "reference":
            fraction = float(config.get("calibration_fraction", 0.1))
            if not np.isfinite(fraction) or not 0 < fraction < 1:
                raise ValueError("calibration_fraction must be in (0,1)")
            calibration_size = int(np.floor(len(x) * fraction))
            if calibration_size < 5 or calibration_size >= len(x):
                raise ValueError(
                    "Calibration split must have at least 5 rows and leave evaluation rows"
                )
            split = split_rng.permutation(rows)
            self.calibration_indices = split[:calibration_size]
            stream_rows = split[calibration_size:]
            fit_scope = "disjoint_calibration_partition"
        else:
            fraction = 0.0
            self.calibration_indices = rows.copy()
            stream_rows = rows
            fit_scope = "all_contexts_transductive_reference"
        encoder = CoverTypeEncoder().fit(x[self.calibration_indices])
        self._encoded = encoder.transform(x)
        self._labels = y
        shuffle_seed = config.get("shuffle_seed", seed)
        shuffle_rng = np.random.default_rng(np.random.SeedSequence([shuffle_seed, 202]))
        self.stream_indices = shuffle_rng.permutation(stream_rows)
        offset_rng = np.random.default_rng(np.random.SeedSequence([seed, 203]))
        start_offset = config.get(
            "start_offset", int(offset_rng.integers(len(self.stream_indices)))
        )
        if (
            isinstance(start_offset, bool)
            or not isinstance(start_offset, (int, np.integer))
            or not 0 <= start_offset < len(self.stream_indices)
        ):
            raise ValueError("start_offset must index the shuffled stream")
        self.start_offset = int(start_offset)
        # These arrays support auditing but are never given to an agent.
        self.calibration_indices.setflags(write=False)
        self.stream_indices.setflags(write=False)
        preprocessing = encoder.manifest()
        self._manifest = {
            "schema_version": 1,
            "name": "covtype",
            "family": config.get("family", "stationary"),
            "track": track,
            "seed": seed,
            "horizon": horizon,
            "context_dim": 94,
            "num_actions": 7,
            "dataset": data_manifest,
            "data_hash": data_manifest["array_file_sha256"],
            "preprocessing": preprocessing,
            "preprocessing_sha256": preprocessing["preprocessing_sha256"],
            "preprocessing_fit_scope": fit_scope,
            "preprocessing_seed": preprocessing_seed,
            "calibration_fraction": fraction,
            "calibration_rows": len(self.calibration_indices),
            "stream_rows": len(self.stream_indices),
            "calibration_indices_sha256": array_sha256(self.calibration_indices),
            "stream_indices_sha256": array_sha256(self.stream_indices),
            "shuffle_seed": shuffle_seed,
            "start_offset": self.start_offset,
            "wraparound": "fixed_shuffled_order_repeated_without_reshuffle",
            "change_rounds": self.changes.tolist(),
            "change_index_convention": "zero_based_first_changed_round",
            "label_permutation": "(zero_based_label + regime_id) modulo 7",
            "regret_definition": "covtype_perfect_label_mistakes",
        }
        # Acquisition timestamps/absolute storage locations do not define a world.
        identity = copy.deepcopy(self._manifest)
        identity["dataset"].pop("prepared_utc", None)
        self._manifest["environment_sha256"] = object_sha256(identity)

    def round(self, t: int) -> RoundData:
        check_round(t, self.horizon)
        row = self.stream_indices[(self.start_offset + t) % len(self.stream_indices)]
        regime = int(np.searchsorted(self.changes, t, side="right"))
        changed = regime > 0 and self.changes[regime - 1] == t
        label = (int(self._labels[row]) + regime) % 7
        rewards = np.zeros(7, dtype=np.float64)
        rewards[label] = 1.0
        return RoundData(
            self._encoded[row].astype(np.float32), rewards, rewards, regime, bool(changed)
        )

    def manifest(self) -> dict:
        return copy.deepcopy(self._manifest)

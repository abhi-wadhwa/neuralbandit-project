"""Strict, portable experiment schemas and deterministic sweep expansion."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class CommitteeConfig(StrictModel):
    hidden_sizes: list[int] = [1, 5, 25, 50, 100]
    learning_rates: list[float] = [0.01, 0.1, 1.0]
    activation: Literal["sigmoid"] = "sigmoid"
    bias: bool = False
    hidden_bias: bool | None = None
    output_bias: bool | None = None
    bias_initialization: Literal["legacy_random", "zero"] = "legacy_random"
    loss: Literal["half_squared_error", "binary_cross_entropy"] = "half_squared_error"
    loss_scale: float = Field(default=1.0, gt=0)
    track_update_norms: bool = False
    optimizer: Literal["sgd"] = "sgd"

    @model_validator(mode="after")
    def valid_bank(self):
        if not self.hidden_sizes or any(x <= 0 for x in self.hidden_sizes):
            raise ValueError("hidden_sizes must be a nonempty list of positive integers")
        if not self.learning_rates or any(x <= 0 for x in self.learning_rates):
            raise ValueError("learning_rates must be finite and positive")
        if len(set(self.hidden_sizes)) != len(self.hidden_sizes):
            raise ValueError("duplicate hidden sizes obscure committee identity")
        if len(set(self.learning_rates)) != len(self.learning_rates):
            raise ValueError("duplicate learning rates obscure committee identity")
        return self


class SelectorConfig(StrictModel):
    kind: Literal["exp3", "discounted_exp3", "reset_exp3", "uniform"] = "exp3"
    model_exploration: float = Field(default=0.1, gt=0, le=1)
    learning_rate: Literal["gamma_over_num_models"] = "gamma_over_num_models"
    half_life_rounds: float | None = Field(default=None, gt=0)
    discount: float | None = Field(default=None, gt=0, le=1)
    reset_interval: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def valid_selector(self):
        if self.half_life_rounds is not None and self.discount is not None:
            raise ValueError("choose half_life_rounds or discount, not both")
        if (
            self.kind == "discounted_exp3"
            and self.half_life_rounds is None
            and self.discount is None
        ):
            raise ValueError("discounted_exp3 requires a retention parameter")
        if self.kind != "discounted_exp3" and (
            self.half_life_rounds is not None or self.discount is not None
        ):
            raise ValueError("retention parameters are only valid for discounted_exp3")
        if (self.kind == "reset_exp3") != (self.reset_interval is not None):
            raise ValueError("reset_interval must be specified exactly for reset_exp3")
        return self


class AgentConfig(StrictModel):
    name: Literal[
        "neuralbandit1",
        "neuralbandit2",
        "neuralbandit3",
        "linucb",
        "discounted_linucb",
        "linear_cts",
        "banditron",
    ] = "neuralbandit2"
    label: str | None = None
    action_exploration: float = Field(default=0.005, gt=0, le=1)
    committee: CommitteeConfig = Field(default_factory=CommitteeConfig)
    selector: SelectorConfig = Field(default_factory=SelectorConfig)
    importance_weighting: Literal[
        "conditional_behavior", "marginal_behavior", "normalized_marginal", "none"
    ] = "conditional_behavior"
    selector_feedback: Literal["selected_model", "shared_action"] = "selected_model"
    alpha: float = Field(default=1.0, ge=0)
    regularization: float = Field(default=1.0, gt=0)
    discount: float = Field(default=0.99, gt=0, le=1)
    v: float = Field(default=1.0, gt=0)
    learning_rate: float = Field(default=1.0, gt=0)
    fit_intercept: bool = False

    @model_validator(mode="after")
    def valid_feedback(self):
        if self.name != "neuralbandit2" and (
            self.importance_weighting != "conditional_behavior"
            or self.selector_feedback != "selected_model"
        ):
            raise ValueError("marginal/shared feedback extensions require neuralbandit2")
        return self


class EnvironmentConfig(StrictModel):
    name: Literal["synthetic", "covtype"] = "synthetic"
    label: str | None = None
    family: Literal["stationary", "abrupt", "gradual", "irregular"] = "stationary"
    context_dim: int = Field(default=20, gt=0)
    num_actions: int = Field(default=7, gt=1)
    reward: Literal["bernoulli_nonlinear", "bernoulli_linear"] = "bernoulli_nonlinear"
    change_rounds: list[int] | None = None
    drift_interval: int = Field(default=5000, gt=0)
    gradual_width: int = Field(default=2000, gt=0)
    irregular_min_dwell: int = Field(default=3000, gt=0)
    irregular_max_dwell: int = Field(default=10000, gt=0)
    data_dir: str = "data/covtype"
    calibration_fraction: float = Field(default=0.1, gt=0, lt=1)
    preprocessing_seed: int = Field(default=42, ge=0)
    shuffle_seed: int | None = Field(default=None, ge=0)
    drift_mode: Literal["parameters", "label_permutation"] = "parameters"
    nonlinear_scale: float = Field(default=1.0, gt=0)
    start_offset: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def valid_schedule(self):
        if self.name == "covtype":
            self.context_dim, self.num_actions = 94, 7
            if self.family == "gradual":
                raise ValueError("gradual drift is provided by the synthetic environment")
        if self.irregular_max_dwell < self.irregular_min_dwell:
            raise ValueError("maximum dwell time must be >= minimum dwell time")
        if self.change_rounds is not None:
            if (
                any(t <= 0 for t in self.change_rounds)
                or sorted(set(self.change_rounds)) != self.change_rounds
            ):
                raise ValueError("change_rounds must be strictly increasing positive integers")
            if self.family == "stationary" and self.change_rounds:
                raise ValueError("stationary environment cannot have changes")
        return self


class LoggingConfig(StrictModel):
    interval: int = Field(default=1000, gt=0)
    checkpoint_interval: int = Field(default=5000, gt=0)
    full_round_trace: bool = False
    diagnostics: bool = True


class RunConfig(StrictModel):
    schema_version: Literal[1] = 1
    experiment: str
    track: Literal["extension", "reference", "smoke", "pilot", "tuning"] = "extension"
    seeds: list[int]
    horizon: int = Field(gt=0)
    device: Literal["cpu"] = "cpu"
    threads_per_worker: int = Field(default=1, gt=0)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    tuning_group: str | None = None
    reference_horizon_verified: bool = False
    reference_partial: bool = False
    selection_hash: str | None = None
    selection_key: str | None = None
    selection_applied: bool = False

    @model_validator(mode="after")
    def valid_run(self):
        if (
            not self.seeds
            or any(s < 0 for s in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("seeds must be nonempty, unique, and nonnegative")
        if self.environment.change_rounds and max(self.environment.change_rounds) >= self.horizon:
            raise ValueError("explicit changes must occur strictly before the horizon")
        if self.track == "reference" and not self.reference_partial:
            if not self.reference_horizon_verified or self.horizon != 2_500_000:
                raise ValueError(
                    "full reference requires audited 2,500,000 rounds and reference_horizon_verified"
                )
        return self


def deep_merge(base: dict, updates: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def resolve_configs(path: str | Path, selection: str | Path | None = None) -> list[dict]:
    """Expand declarative variants/environments; validate each resulting full run."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    variants = raw.pop(
        "variants", [{"label": raw.get("agent", {}).get("label", "default"), "overrides": {}}]
    )
    environments = raw.pop("environments", [{}])
    chosen = {}
    if selection is not None:
        selected = json.loads(Path(selection).read_text(encoding="utf-8"))
        if selected.get("status") != "frozen":
            raise ValueError("selection must have status=frozen")
        chosen = selected["selections"]
    configs = []
    for variant in variants:
        if set(variant) - {"label", "overrides", "tuning_group", "selection_key"}:
            raise ValueError("unknown variant fields")
        for env in environments:
            if not isinstance(env, dict):
                raise ValueError("environment variants must be mappings")
            merged = deep_merge(raw, variant.get("overrides", {}))
            merged["environment"] = deep_merge(merged.get("environment", {}), env)
            label = variant.get("label")
            if label and label != "default":
                merged.setdefault("agent", {})["label"] = label
            if variant.get("tuning_group"):
                merged["tuning_group"] = variant["tuning_group"]
            selection_key = variant.get("selection_key")
            if selection_key:
                merged["selection_key"] = selection_key
            if selection is not None and selection_key:
                if selection_key not in chosen:
                    raise ValueError(f"frozen selection lacks required group {selection_key!r}")
                selected_agent = copy.deepcopy(chosen[selection_key]["agent"])
                selected_agent["label"] = label
                merged["agent"] = selected_agent
                merged["selection_hash"] = canonical_hash(selected)
                merged["selection_applied"] = True
            config = RunConfig.model_validate(merged)
            value = config.model_dump(mode="json", exclude_none=True)
            value["agent"]["label"] = value["agent"].get("label") or value["agent"]["name"]
            value["environment"]["label"] = (
                value["environment"].get("label")
                or f"{value['environment']['name']}_{value['environment']['family']}"
            )
            for seed in config.seeds:
                single = copy.deepcopy(value)
                single["seeds"] = [seed]
                configs.append(single)
    identities = [canonical_hash(c) for c in configs]
    if len(set(identities)) != len(identities):
        raise ValueError("sweep contains duplicate runs")
    return configs

"""Environment factory; only the runner/evaluator should import privileged records."""

from .base import Environment, RoundData
from .covtype_stream import CoverTypeEnvironment
from .synthetic import SyntheticEnvironment


def build_environment(
    config: dict, horizon: int, seed: int, track: str = "extension"
) -> Environment:
    name = config.get("name", "synthetic")
    if name == "synthetic":
        return SyntheticEnvironment(config, horizon, seed, track)
    if name == "covtype":
        return CoverTypeEnvironment(config, horizon, seed, track)
    raise ValueError(f"Unknown environment: {name}")


__all__ = [
    "CoverTypeEnvironment",
    "Environment",
    "RoundData",
    "SyntheticEnvironment",
    "build_environment",
]

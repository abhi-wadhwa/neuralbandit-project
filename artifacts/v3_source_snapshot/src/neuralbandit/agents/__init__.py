"""Bandit agents; builders accept agent-only configuration, never environments."""

from .base import Decision
from .discounted_linucb import DiscountedLinUCB
from .historical import Banditron
from .linucb import LinearAgent
from .neuralbandit import NeuralBanditAgent


def build_agent(config: dict, context_dim: int, num_actions: int, seed: int):
    name = config.get("name", "neuralbandit2")
    if name in {"neuralbandit1", "fixed_neuralbandit1", "neuralbandit2", "neuralbandit3"}:
        return NeuralBanditAgent(config, context_dim, num_actions, seed)
    if name in {"linucb", "linear_cts", "cts", "linear_thompson"}:
        return LinearAgent(config, context_dim, num_actions, seed)
    if name in {"discounted_linucb", "dlinucb"}:
        return DiscountedLinUCB(config, context_dim, num_actions, seed)
    if name == "banditron":
        return Banditron(config, context_dim, num_actions, seed)
    raise ValueError(f"unknown agent name: {name}")


__all__ = [
    "Banditron",
    "Decision",
    "DiscountedLinUCB",
    "LinearAgent",
    "NeuralBanditAgent",
    "build_agent",
]

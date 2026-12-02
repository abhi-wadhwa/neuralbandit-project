"""NeuralBandit1/2 and explicitly documented NeuralBandit3 interpretation."""

from __future__ import annotations

import copy

import numpy as np

from .base import Decision, TokenAgent
from .committee import Committee
from .selectors import selector_from_config


class NeuralBanditAgent(TokenAgent):
    def __init__(self, config: dict, context_dim: int, num_actions: int, seed: int):
        super().__init__(context_dim, num_actions, seed)
        self.config = copy.deepcopy(config)
        self.name = config.get("name", "neuralbandit2")
        self.epsilon = float(config.get("action_exploration", 0.005))
        if not np.isfinite(self.epsilon) or not 0 < self.epsilon <= 1:
            raise ValueError("action exploration must be in (0,1]")
        if config.get("importance_weighting", "conditional_behavior") != "conditional_behavior":
            raise ValueError(
                "only disclosed conditional_behavior importance weighting is implemented"
            )
        if config.get("network_backend", "numpy") != "numpy":
            raise ValueError("only verified numpy analytic-gradient backend is implemented")
        committee_config = copy.deepcopy(config.get("committee", {}))
        if self.name in {"neuralbandit1", "fixed_neuralbandit1"}:
            committee_config.setdefault("hidden_sizes", [25])
            committee_config.setdefault("learning_rates", [0.1])
            if len(committee_config["hidden_sizes"]) * len(committee_config["learning_rates"]) != 1:
                raise ValueError("NeuralBandit1 requires exactly one configuration")
        self.committee = Committee(context_dim, num_actions, committee_config, self.init_rng)
        selector_cfg = config.get("selector", {})
        self.selectors = [
            selector_from_config(self.committee.num_models, selector_cfg)
            for _ in range(num_actions if self.name == "neuralbandit3" else 1)
        ]
        self.implementation_metadata = {
            "source": "https://arxiv.org/abs/1409.8191",
            "network_backend": "numpy analytic gradients, independently checked with PyTorch autograd",
            "parameter_dtype": "float64",
            "action_propensity_kind": "conditional on sampled model (or model vector for NB3)",
            "importance_weighting": "same actual behavior propensity for every played-action network",
            "source_choices": [
                "half-squared error scaling",
                "bias=" + str(self.committee.bias),
                "smallest-index argmax ties",
            ],
            "nb3_feedback_interpretation": (
                "all action-specific selectors receive global observed reward / their sampled model probability; "
                "literal Algorithm 3 interpretation, not independently verified author-code equivalence"
                if self.name == "neuralbandit3"
                else None
            ),
        }

    def act(self, context: np.ndarray) -> Decision:
        x = self._before_act(context)
        if self.name == "neuralbandit3":
            qs = np.stack([s.probabilities() for s in self.selectors])
            models = np.array(
                [self.selector_rng.choice(self.committee.num_models, p=q) for q in qs]
            )
            predictions = self.committee.predict_all(x)
            scores = predictions[models, np.arange(self.num_actions)]
            greedy = int(scores.argmax())
            p = np.full(self.num_actions, self.epsilon / self.num_actions)
            p[greedy] += 1 - self.epsilon
            action = int(self.action_rng.choice(self.num_actions, p=p))
            model = int(models[action])
            return self._issue(
                x,
                action,
                p[action],
                model,
                qs[action, model],
                chosen_models=models,
                chosen_model_probabilities=qs[np.arange(self.num_actions), models],
            )
        q = self.selectors[0].probabilities()
        model = int(self.selector_rng.choice(self.committee.num_models, p=q))
        scores = self.committee.predict_model(model, x)
        greedy = int(scores.argmax())
        p = np.full(self.num_actions, self.epsilon / self.num_actions)
        p[greedy] += 1 - self.epsilon
        action = int(self.action_rng.choice(self.num_actions, p=p))
        return self._issue(x, action, p[action], model, q[model])

    def observe(self, token: int, reward: float) -> None:
        cache = self._observation(token, reward)
        decision = cache["decision"]
        self.committee.update(
            cache["context"], decision.action, float(reward), decision.action_propensity
        )
        if self.name == "neuralbandit3":
            # Literal Algorithm 3 reading: each action-specific selector receives
            # the observed global reward for its sampled model, not unobserved rewards.
            for selector, model, p in zip(
                self.selectors,
                cache["chosen_models"],
                cache["chosen_model_probabilities"],
                strict=True,
            ):
                selector.update(int(model), float(reward), float(p))
        else:
            self.selectors[0].update(decision.model, float(reward), decision.model_propensity)
        self.pending = None

    def diagnostics(self, context: np.ndarray) -> dict:
        x = self._context(context)
        qs = np.stack([s.probabilities() for s in self.selectors])
        return {
            "predictions": self.committee.predict_all(x),
            "model_probabilities": qs.mean(axis=0),
            "action_model_probabilities": qs.copy(),
            "propensity_kind": "conditional_on_whole_sampled_model_vector"
            if self.name == "neuralbandit3"
            else "conditional_on_selected_model",
        }

    def state_dict(self) -> dict:
        return {
            "base": self._base_state(),
            "config": copy.deepcopy(self.config),
            "committee": self.committee.state_dict(),
            "selectors": [s.state_dict() for s in self.selectors],
        }

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config:
            raise ValueError("agent checkpoint configuration mismatch")
        if len(state["selectors"]) != len(self.selectors):
            raise ValueError("selector count mismatch")
        self.committee.load_state_dict(state["committee"])
        for selector, source in zip(self.selectors, state["selectors"], strict=True):
            selector.load_state_dict(source)
        self._load_base(state["base"])

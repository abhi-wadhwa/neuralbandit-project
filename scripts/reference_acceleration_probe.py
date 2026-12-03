"""Isolated NB3 execution probe: no change to the frozen package or running jobs.

This prototype computes only sampled member/action predictions and batches
categorical draws. Its numerical validation is separate from research evidence.
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import hashlib
import io
import json
import pstats
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from neuralbandit.agents.neuralbandit import NeuralBanditAgent

ORIGINAL_ACT = NeuralBanditAgent.act
ORIGINAL_OBSERVE = NeuralBanditAgent.observe


def selected_scores(committee, x, models):
    scores = np.empty(committee.num_actions, dtype=np.float64)
    locations = [committee.model_locations[m] for m in models]
    for gi, g in enumerate(committee.groups):
        actions = np.array([a for a, loc in enumerate(locations) if loc[0] == gi])
        if not len(actions):
            continue
        local = np.array([locations[a][1] for a in actions])
        hidden = expit(
            np.einsum("d,ndh->nh", x, g["w1"][local, actions], optimize=False)
            + g["b1"][local, actions]
        )
        scores[actions] = expit(
            np.einsum("nh,nh->n", hidden, g["w2"][local, actions], optimize=False)
            + g["b2"][local, actions]
        )
    return scores


def batched_probabilities(selectors):
    logs = np.stack([s.log_weights for s in selectors])
    weights = np.exp(logs - logs.max(axis=1, keepdims=True))
    gamma = np.array([s.gamma for s in selectors])[:, None]
    return (1 - gamma) * weights / weights.sum(axis=1, keepdims=True) + gamma / logs.shape[1]


def optimized_act(self, context):
    if self.name != "neuralbandit3" or any(s.kind != "exp3" for s in self.selectors):
        return ORIGINAL_ACT(self, context)
    x = self._before_act(context)
    qs = batched_probabilities(self.selectors)
    cdf = np.cumsum(qs, axis=1)
    cdf /= cdf[:, -1, None]
    draws = self.selector_rng.random(self.num_actions)
    models = (draws[:, None] >= cdf).sum(axis=1)
    scores = selected_scores(self.committee, x, models)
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


def optimized_observe(self, token, reward):
    if self.name != "neuralbandit3" or any(s.kind != "exp3" for s in self.selectors):
        return ORIGINAL_OBSERVE(self, token, reward)
    cache = self._observation(token, reward)
    decision = cache["decision"]
    self.committee.update(
        cache["context"], decision.action, float(reward), decision.action_propensity
    )
    logs = np.stack([s.log_weights for s in self.selectors])
    logs *= np.array([s.discount for s in self.selectors])[:, None]
    increments = np.array([s.eta for s in self.selectors]) * float(reward)
    increments /= cache["chosen_model_probabilities"]
    logs[np.arange(self.num_actions), cache["chosen_models"]] += increments
    logs -= logs.max(axis=1, keepdims=True)
    if not np.isfinite(logs).all():
        raise FloatingPointError("nonfinite selector weights")
    for i, selector in enumerate(self.selectors):
        selector.log_weights[:] = logs[i]
        selector.rounds += 1
    self.pending = None


def equal(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def build(seed, hidden_bias=False):
    return NeuralBanditAgent(
        {
            "name": "neuralbandit3",
            "action_exploration": 0.005,
            "committee": {
                "hidden_sizes": [1, 5, 25, 50, 100],
                "learning_rates": [0.01, 0.1, 1.0],
                "hidden_bias": hidden_bias,
                "output_bias": hidden_bias,
            },
            "selector": {"kind": "exp3", "model_exploration": 0.1},
        },
        94,
        7,
        seed,
    )


def verify(rounds):
    rng = np.random.default_rng(920013)
    records = []
    for hidden_bias in [False, True]:
        original = build(920014, hidden_bias)
        optimized = copy.deepcopy(original)
        for t in range(rounds):
            # Binary reference-like and continuous contexts exercise both arithmetic paths.
            x = rng.integers(0, 2, 94).astype(np.float64) if t % 2 else rng.uniform(-1, 1, 94)
            qs = np.stack([s.probabilities() for s in original.selectors])
            np.testing.assert_array_equal(qs, batched_probabilities(original.selectors))
            models = rng.integers(0, 15, 7)
            exact_scores = original.committee.predict_all(x)[models, np.arange(7)]
            np.testing.assert_array_equal(
                exact_scores, selected_scores(original.committee, x, models)
            )
            decision_a = original.act(x)
            decision_b = optimized_act(optimized, x)
            assert decision_a == decision_b, (t, decision_a, decision_b)
            assert equal(original.pending, optimized.pending), t
            reward = float(rng.random() < 0.6)
            original.observe(decision_a.token, reward)
            optimized_observe(optimized, decision_b.token, reward)
            if t % 100 == 0 or t == rounds - 1:
                assert equal(original.state_dict(), optimized.state_dict()), t
        records.append(
            {"hidden_and_output_bias": hidden_bias, "rounds": rounds, "bitwise_equal": True}
        )
    return records


def measure(rounds, optimized, profile=False):
    agent = build(920015)
    rng = np.random.default_rng(920016)
    # Fixed feedback and contexts profile execution, not a policy outcome.
    contexts = rng.integers(0, 2, (128, 94)).astype(np.float64)
    rewards = rng.integers(0, 2, 128).astype(float)
    profiler = cProfile.Profile() if profile else None
    if profiler:
        profiler.enable()
    start = perf_counter()
    for t in range(rounds):
        if optimized:
            decision = optimized_act(agent, contexts[t % 128])
            optimized_observe(agent, decision.token, rewards[t % 128])
        else:
            decision = agent.act(contexts[t % 128])
            agent.observe(decision.token, rewards[t % 128])
    elapsed = perf_counter() - start
    report = None
    if profiler:
        profiler.disable()
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumtime").print_stats(25)
        report = stream.getvalue()
    return {"seconds": elapsed, "rounds": rounds, "optimized": optimized, "profile": report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verification-rounds", type=int, default=2000)
    parser.add_argument("--timing-rounds", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("runs/reference_acceleration_probe"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        checks = verify(args.verification_rounds)
        timings = [measure(args.timing_rounds, choice) for choice in [False, True, True, False]]
        profiles = [measure(1000, choice, True) for choice in [False, True]]
    result = {
        "scope": "Execution optimization prototype, not research evidence or deployed backend",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checks": checks,
        "timings": timings,
        "speedup": np.mean([t["seconds"] for t in timings if not t["optimized"]])
        / np.mean([t["seconds"] for t in timings if t["optimized"]]),
        "profiles": profiles,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "profiles"}, indent=2))


if __name__ == "__main__":
    main()

"""Exact finite-outcome oracles for the two optional Rao-Blackwell estimators."""

import copy

import numpy as np
import pytest

from neuralbandit.agents import build_agent
from neuralbandit.agents.selectors import Exp3Selector


def configuration(weighting="marginal_behavior", feedback="shared_action", **selector):
    return {
        "name": "neuralbandit2",
        "action_exploration": 0.005,
        "importance_weighting": weighting,
        "selector_feedback": feedback,
        "committee": {"hidden_sizes": [2, 5], "learning_rates": [0.01, 0.1]},
        "selector": {"kind": "exp3", "model_exploration": 0.1, **selector},
    }


def assert_tree_equal(left, right):
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            assert_tree_equal(a, b)
    else:
        assert left == right


def test_exact_enumeration_unbiasedness_and_psd_variance_reduction():
    selector = Exp3Selector(3, gamma=0.1)
    selector.log_weights[:] = [-1, 0.2, 0.8]
    q = selector.probabilities()
    policies = np.full((3, 3), 0.005 / 3)
    policies[np.arange(3), [0, 1, 1]] += 0.995
    p = q @ policies
    rewards, gradient = np.array([0.2, 0.8, 0.1]), np.array([0.2, -0.3, 0.4])
    probabilities, gradients, marginal_gradients, scores, shared_scores = [], [], [], [], []
    for model in range(3):
        for action in range(3):
            probabilities.append(q[model] * policies[model, action])
            gradients.append(np.eye(3)[action] * gradient[action] / policies[model, action])
            marginal_gradients.append(np.eye(3)[action] * gradient[action] / p[action])
            scores.append(np.eye(3)[model] * rewards[action] / q[model])
            shared_scores.append(rewards[action] * policies[:, action] / p[action])
            actual = copy.deepcopy(selector)
            actual.update_shared(rewards[action], policies[:, action], p[action])
            expected = selector.log_weights + selector.eta * shared_scores[-1]
            np.testing.assert_allclose(actual.log_weights, expected - expected.max(), atol=1e-15)
    joint = np.asarray(probabilities)
    for original, improved, expected_mean in [
        (gradients, marginal_gradients, gradient),
        (scores, shared_scores, policies @ rewards),
    ]:
        original, improved = np.asarray(original), np.asarray(improved)
        np.testing.assert_allclose(joint @ original, expected_mean, atol=1e-14)
        np.testing.assert_allclose(joint @ improved, expected_mean, atol=1e-14)
        original -= expected_mean
        improved -= expected_mean
        reduction = (original.T * joint) @ original - (improved.T * joint) @ improved
        assert np.linalg.eigvalsh(reduction).min() > -1e-12
        assert np.trace(reduction) > 1


@pytest.mark.parametrize(
    "kind,extras",
    [
        ("exp3", {}),
        ("discounted_exp3", {"discount": 0.7}),
        ("reset_exp3", {"reset_interval": 2}),
        ("uniform", {}),
    ],
)
def test_shared_feedback_identical_experts_only_common_shift_and_retention(kind, extras):
    selector = Exp3Selector(3, kind=kind, **extras)
    selector.log_weights[:] = [-2, -1, 0]
    before = selector.log_weights.copy()
    selector.update_shared(0.8, np.full(3, 0.2), 0.2)
    np.testing.assert_allclose(selector.log_weights, before * selector.discount, atol=1e-15)
    selector.update_shared(0, np.full(3, 0.2), 0.2)
    expected = np.zeros(3) if kind == "reset_exp3" else before * selector.discount**2
    np.testing.assert_allclose(selector.log_weights, expected, atol=1e-15)


@pytest.mark.parametrize("weighting", ["conditional_behavior", "marginal_behavior"])
@pytest.mark.parametrize("feedback", ["selected_model", "shared_action"])
def test_agent_caches_correct_preupdate_probabilities_and_updates(weighting, feedback):
    cfg = configuration(weighting, feedback)
    agent = build_agent(cfg, 3, 3, 11)
    x = np.array([0.7, -0.2, 0.3])
    for _ in range(25):
        predictions = agent.committee.predict_all(x)
        policies = np.full(predictions.shape, agent.epsilon / 3)
        policies[np.arange(len(predictions)), predictions.argmax(axis=1)] += 1 - agent.epsilon
        q = agent.selectors[0].probabilities()
        p = q @ policies
        decision = agent.act(x)
        assert decision.action_propensity == pytest.approx(
            policies[decision.model, decision.action]
        )
        propensity = (
            p[decision.action] if weighting == "marginal_behavior" else decision.action_propensity
        )
        if agent.uses_expert_policies:
            assert agent.pending["network_update_propensity"] == pytest.approx(propensity)
            np.testing.assert_array_equal(
                agent.pending["expert_action_probabilities"], policies[:, decision.action]
            )
        expected_committee = copy.deepcopy(agent.committee)
        expected_committee.update(x, decision.action, 1.0, propensity)
        expected_selector = copy.deepcopy(agent.selectors[0])
        if feedback == "shared_action":
            scores = policies[:, decision.action] / p[decision.action]
            expected_selector.log_weights += expected_selector.eta * scores
            expected_selector.log_weights -= expected_selector.log_weights.max()
            expected_selector.rounds += 1
        else:
            expected_selector.update(decision.model, 1.0, decision.model_propensity)
        agent.observe(decision.token, 1.0)
        assert_tree_equal(agent.committee.state_dict(), expected_committee.state_dict())
        assert_tree_equal(agent.selectors[0].state_dict(), expected_selector.state_dict())


@pytest.mark.parametrize(
    "weighting,feedback",
    [
        ("marginal_behavior", "selected_model"),
        ("conditional_behavior", "shared_action"),
        ("marginal_behavior", "shared_action"),
    ],
)
def test_new_modes_pending_checkpoint_diagnostic_isolation_and_scalar_feedback(weighting, feedback):
    cfg = configuration(weighting, feedback, kind="discounted_exp3", half_life_rounds=20)
    original = build_agent(cfg, 3, 3, 8)
    x = np.array([0.2, 0.3, -0.8])
    decision = original.act(x)
    saved = original.state_dict()
    original.diagnostics(x)
    with pytest.raises(ValueError):
        original.observe(decision.token, np.array([1.0, 0.0, 1.0]))
    assert_tree_equal(original.state_dict(), saved)
    resumed = build_agent(cfg, 3, 3, 999)
    resumed.load_state_dict(saved)
    for current in (original, resumed):
        current.observe(decision.token, 1.0)
    for step in range(40):
        left, right = original.act(x), resumed.act(x)
        assert left == right
        original.observe(left.token, float(step % 2))
        resumed.observe(right.token, float(step % 2))
        assert_tree_equal(original.state_dict(), resumed.state_dict())


def test_explicit_legacy_options_match_defaults_exactly():
    cfg = configuration("conditional_behavior", "selected_model")
    default = copy.deepcopy(cfg)
    del default["importance_weighting"]
    del default["selector_feedback"]
    agents = [build_agent(c, 3, 3, 5) for c in (cfg, default)]
    rng = np.random.default_rng(6)
    for _ in range(100):
        x, reward = rng.normal(size=3), float(rng.integers(2))
        decisions = [agent.act(x) for agent in agents]
        assert decisions[0] == decisions[1]
        for agent, decision in zip(agents, decisions, strict=True):
            agent.observe(decision.token, reward)
        assert_tree_equal(agents[0].committee.state_dict(), agents[1].committee.state_dict())
        assert_tree_equal(agents[0].selectors[0].state_dict(), agents[1].selectors[0].state_dict())


@pytest.mark.parametrize("name", ["neuralbandit1", "neuralbandit3"])
def test_extensions_reject_other_neural_agent_names(name):
    cfg = configuration()
    cfg["name"] = name
    with pytest.raises(ValueError, match="require NeuralBandit2"):
        build_agent(cfg, 3, 3, 0)


def test_invalid_shared_mixture_rejected_without_mutation():
    selector = Exp3Selector(2)
    before = selector.state_dict()
    with pytest.raises(ValueError, match="disagrees"):
        selector.update_shared(1.0, np.array([0.9, 0.1]), 0.9)
    assert_tree_equal(before, selector.state_dict())

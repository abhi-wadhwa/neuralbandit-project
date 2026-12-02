"""Objective, independent-bias, normalization, and stable BCE gradient oracles."""

import copy

import numpy as np
import pytest
from scipy.special import expit

from neuralbandit.agents import build_agent
from neuralbandit.agents.committee import Committee


def agent_config(weighting="marginal_behavior", **committee):
    return {
        "name": "neuralbandit2",
        "importance_weighting": weighting,
        "action_exploration": 0.05,
        "committee": {"hidden_sizes": [2, 5], "learning_rates": [0.01, 0.1], **committee},
    }


def compare_parameters(left, right, exact=False):
    for a, b in zip(left.groups, right.groups, strict=True):
        for key in ("w1", "w2", "b1", "b2"):
            if exact:
                np.testing.assert_array_equal(a[key], b[key])
            else:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("hidden,output", [(True, False), (False, True), (True, True)])
def test_zero_bias_initialization_preserves_every_weight_and_initial_prediction(hidden, output):
    cfg = {"hidden_sizes": [2, 5], "learning_rates": [0.01, 0.1]}
    original = Committee(3, 3, cfg, np.random.default_rng(123))
    enabled = Committee(
        3,
        3,
        {**cfg, "hidden_bias": hidden, "output_bias": output, "bias_initialization": "zero"},
        np.random.default_rng(123),
    )
    compare_parameters(original, enabled, exact=True)
    x = np.array([0.2, -0.3, 0.8])
    np.testing.assert_array_equal(original.predict_all(x), enabled.predict_all(x))
    enabled.update(x, 1, 1.0, 0.2)
    for group in enabled.groups:
        assert bool(np.any(group["b1"] != 0)) == hidden
        assert bool(np.any(group["b2"] != 0)) == output
        np.testing.assert_array_equal(group["b1"][:, [0, 2]], 0)
        np.testing.assert_array_equal(group["b2"][:, [0, 2]], 0)


def test_hidden_bias_breaks_logit_parity_output_bias_does_not():
    cfg = {
        "hidden_sizes": [3],
        "learning_rates": [0.1],
        "output_bias": True,
        "bias_initialization": "zero",
    }
    original = Committee(2, 2, cfg, np.random.default_rng(8))
    hidden = Committee(2, 2, {**cfg, "hidden_bias": True}, np.random.default_rng(8))
    x = np.random.default_rng(9).normal(size=(100, 2))

    def paired_logits(bank):
        group = bank.groups[0]
        weight, output = group["w1"][0, 0], group["w2"][0, 0]
        bias, intercept = group["b1"][0, 0], group["b2"][0, 0]
        return (expit(x @ weight + bias) + expit(-x @ weight + bias)) @ output + 2 * intercept

    original.groups[0]["b2"][:] = 0.7
    assert np.ptp(paired_logits(original)) < 1e-14
    hidden.groups[0]["b1"][0, 0] = [-1, 0.4, 1]
    assert np.ptp(paired_logits(hidden)) > 1e-4


@pytest.mark.parametrize("bias", [False, True])
def test_legacy_random_initialization_draw_order_and_archived_state(bias):
    cfg = {"hidden_sizes": [2, 4], "learning_rates": [0.01, 0.1], "bias": bias}
    bank = Committee(3, 2, cfg, np.random.default_rng(42))
    oracle_rng = np.random.default_rng(42)
    for group in bank.groups:
        h = group["width"]
        for model in range(2):
            np.testing.assert_array_equal(
                group["w1"][model], oracle_rng.uniform(-0.5, 0.5, (2, 3, h))
            )
            np.testing.assert_array_equal(group["w2"][model], oracle_rng.uniform(-0.5, 0.5, (2, h)))
            if bias:
                np.testing.assert_array_equal(
                    group["b1"][model], oracle_rng.uniform(-0.5, 0.5, (2, h))
                )
                np.testing.assert_array_equal(group["b2"][model], oracle_rng.uniform(-0.5, 0.5, 2))
    old = bank.state_dict()
    for key in ("hidden_bias", "output_bias", "bias_initialization", "loss", "loss_scale"):
        del old[key]
    restored = Committee(3, 2, cfg, np.random.default_rng(0))
    restored.load_state_dict(old)
    compare_parameters(bank, restored, exact=True)


@pytest.mark.parametrize(
    "loss,scale", [("half_squared_error", 1.0), ("binary_cross_entropy", 0.25)]
)
def test_uniform_normalized_ips_and_unweighted_are_pathwise_identical(loss, scale):
    configs = [
        agent_config(
            mode,
            loss=loss,
            loss_scale=scale,
            hidden_bias=True,
            output_bias=True,
            bias_initialization="zero",
        )
        for mode in ("normalized_marginal", "none")
    ]
    for cfg in configs:
        cfg["action_exploration"] = 1.0
    left, right = [build_agent(cfg, 3, 3, 8) for cfg in configs]
    rng = np.random.default_rng(19)
    for _ in range(80):
        x, reward = rng.normal(size=3), float(rng.integers(2))
        a, b = left.act(x), right.act(x)
        assert a == b
        assert left.pending["network_update_propensity"] == 1 / 3
        assert left.pending["network_update_scale"] == 1 / 3
        assert right.pending["network_update_propensity"] == 1
        left.observe(a.token, reward)
        right.observe(b.token, reward)
        compare_parameters(left.committee, right.committee, exact=True)
        np.testing.assert_array_equal(left.selectors[0].log_weights, right.selectors[0].log_weights)


def test_normalized_marginal_equals_learning_rate_divided_by_actions():
    normalized = build_agent(agent_config("normalized_marginal"), 3, 3, 8)
    scaled = build_agent(
        agent_config("marginal_behavior", learning_rates=[0.01 / 3, 0.1 / 3]), 3, 3, 8
    )
    rng = np.random.default_rng(4)
    for _ in range(80):
        x, reward = rng.normal(size=3), float(rng.integers(2))
        a, b = normalized.act(x), scaled.act(x)
        assert a == b
        normalized.observe(a.token, reward)
        scaled.observe(b.token, reward)
        compare_parameters(normalized.committee, scaled.committee)


def test_fixed_state_nonuniform_logging_estimates_different_gradient_targets():
    bank = Committee(2, 3, {"hidden_sizes": [2], "learning_rates": [0.1]}, np.random.default_rng(6))
    x, p, mu = np.array([0.2, -0.7]), np.array([0.7, 0.2, 0.1]), np.array([0.1, 0.8, 0.4])
    total = {mode: np.zeros_like(bank.groups[0]["w1"]) for mode in ("none", "normalized", "summed")}
    mean_gradient = np.zeros_like(bank.groups[0]["w1"])
    for action in range(3):
        # Gradient is affine in reward for both supported losses.
        mean_gradient[:, action] = bank.gradients(x, action, mu[action], 1)[0]["w1"]
        for reward, reward_probability in ((0.0, 1 - mu[action]), (1.0, mu[action])):
            for mode, denominator, scale in (
                ("none", 1.0, 1.0),
                ("normalized", p[action], 1 / 3),
                ("summed", p[action], 1.0),
            ):
                gradient = bank.gradients(x, action, reward, denominator, scale)[0]["w1"]
                total[mode][:, action] += p[action] * reward_probability * gradient
    np.testing.assert_allclose(total["summed"], mean_gradient, atol=1e-16)
    np.testing.assert_allclose(total["normalized"], mean_gradient / 3, atol=1e-16)
    np.testing.assert_allclose(total["none"], mean_gradient * p[None, :, None, None], atol=1e-16)
    assert not np.allclose(total["none"], total["normalized"])


@pytest.mark.parametrize("logit,reward", [(0.0, 1.0), (-1000.0, 1.0), (1000.0, 0.0), (50.0, 0.3)])
def test_bce_with_logits_gradient_matches_independent_pytorch(logit, reward):
    torch = pytest.importorskip("torch")
    cfg = {
        "hidden_sizes": [3],
        "learning_rates": [0.1],
        "hidden_bias": True,
        "output_bias": True,
        "bias_initialization": "zero",
        "loss": "binary_cross_entropy",
        "loss_scale": 0.25,
    }
    bank = Committee(2, 2, cfg, np.random.default_rng(7))
    group = bank.groups[0]
    group["b2"][0, 1] = logit
    x = np.array([0.2, -0.8])
    actual = bank.gradients(x, 1, reward, 0.03, 1 / 2)[0]
    tensors = {
        key: torch.tensor(group[key][0, 1], dtype=torch.float64, requires_grad=True)
        for key in ("w1", "w2", "b1", "b2")
    }
    hidden = torch.sigmoid(torch.tensor(x) @ tensors["w1"] + tensors["b1"])
    predicted_logit = hidden @ tensors["w2"] + tensors["b2"]
    loss = (
        0.25
        * torch.nn.functional.binary_cross_entropy_with_logits(
            predicted_logit, torch.tensor(reward, dtype=torch.float64)
        )
        / 0.03
        / 2
    )
    loss.backward()
    for key, tensor in tensors.items():
        assert np.isfinite(actual[key]).all()
        np.testing.assert_allclose(actual[key][0], tensor.grad.numpy(), rtol=1e-13, atol=1e-14)


def test_unweighted_does_not_predict_entire_bank_and_uses_only_selected_feedback(monkeypatch):
    agent = build_agent(agent_config("none"), 2, 3, 1)

    def forbidden(_context):
        raise AssertionError("unweighted selected-model mode must not forward the full bank")

    monkeypatch.setattr(agent.committee, "predict_all", forbidden)
    decision = agent.act(np.array([0.3, 0.2]))
    assert agent.pending["network_update_propensity"] == 1
    with pytest.raises(ValueError):
        agent.observe(decision.token, np.array([1.0, 0.0, 1.0]))
    agent.observe(decision.token, 1.0)


@pytest.mark.parametrize("weighting", ["none", "normalized_marginal"])
def test_v3_pending_checkpoint_replay(weighting):
    cfg = agent_config(
        weighting,
        loss="binary_cross_entropy",
        loss_scale=0.25,
        hidden_bias=True,
        output_bias=False,
        bias_initialization="zero",
    )
    cfg["selector_feedback"] = "shared_action"
    original = build_agent(cfg, 2, 3, 1)
    x = np.array([0.2, -0.8])
    decision = original.act(x)
    saved = copy.deepcopy(original.state_dict())
    resumed = build_agent(cfg, 2, 3, 91)
    resumed.load_state_dict(saved)
    for agent in (original, resumed):
        agent.observe(decision.token, 1.0)
    for step in range(30):
        a, b = original.act(x), resumed.act(x)
        assert a == b
        original.observe(a.token, float(step % 2))
        resumed.observe(b.token, float(step % 2))
        compare_parameters(original.committee, resumed.committee, exact=True)


def test_archived_state_cannot_silently_change_loss_or_bias_training():
    old = Committee(2, 2, {}, np.random.default_rng(2)).state_dict()
    for cfg in ({"loss": "binary_cross_entropy"}, {"hidden_bias": True}, {"loss_scale": 0.25}):
        incompatible = Committee(2, 2, cfg, np.random.default_rng(2))
        with pytest.raises(ValueError, match="architecture mismatch"):
            incompatible.load_state_dict(old)


@pytest.mark.parametrize(
    "hidden,output", [(False, False), (True, False), (False, True), (True, True)]
)
def test_update_norm_instrumentation_matches_parameter_steps_without_changing_training(
    hidden, output
):
    cfg = {
        "hidden_sizes": [2, 5],
        "learning_rates": [0.01, 0.1],
        "hidden_bias": hidden,
        "output_bias": output,
        "bias_initialization": "zero",
        "loss": "binary_cross_entropy",
        "loss_scale": 0.25,
    }
    plain = Committee(3, 3, cfg, np.random.default_rng(1))
    tracked = Committee(3, 3, {**cfg, "track_update_norms": True}, np.random.default_rng(1))
    x = np.array([0.3, -0.2, 0.5])
    for _ in range(5):
        before = tracked.state_dict()
        plain.update(x, 1, 1.0, 0.2, 1 / 3)
        tracked.update(x, 1, 1.0, 0.2, 1 / 3)
        compare_parameters(plain, tracked, exact=True)
        expected = []
        for group, old in zip(tracked.groups, before["groups"], strict=True):
            for model in range(len(group["rates"])):
                step = np.concatenate(
                    [
                        (group[key][model] - old[key][model]).ravel()
                        for key in ("w1", "w2", "b1", "b2")
                    ]
                )
                expected.append(np.linalg.norm(step))
        np.testing.assert_allclose(tracked.last_update_norms, expected, rtol=1e-12, atol=1e-15)
    resumed = Committee(3, 3, {**cfg, "track_update_norms": True}, np.random.default_rng(111))
    resumed.load_state_dict(tracked.state_dict())
    np.testing.assert_array_equal(resumed.last_update_norms, tracked.last_update_norms)

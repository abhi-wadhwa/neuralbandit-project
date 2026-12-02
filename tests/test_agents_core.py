import copy

import numpy as np
import pytest

from neuralbandit.agents import build_agent
from neuralbandit.agents.committee import Committee
from neuralbandit.agents.selectors import Exp3Selector


def config(name="neuralbandit2", **selector):
    return {
        "name": name,
        "action_exploration": 0.2,
        "committee": {"hidden_sizes": [2, 4], "learning_rates": [0.01, 0.1]},
        "selector": {"kind": "exp3", "model_exploration": 0.15, **selector},
    }


def assert_nested_equal(a, b):
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_nested_equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_selector_hand_calculated_update_and_floors():
    selector = Exp3Selector(3, gamma=0.3, discount=0.8, kind="discounted_exp3")
    selector.log_weights[:] = [-3, -1, 0]
    q = selector.probabilities()
    assert q.sum() == pytest.approx(1)
    assert np.all(q >= 0.1)
    expected = 0.8 * selector.log_weights.copy()
    expected[1] += 0.1 * 0.7 / q[1]
    expected -= expected.max()
    selector.update(1, 0.7, q[1])
    np.testing.assert_allclose(selector.log_weights, expected, rtol=0, atol=1e-15)


def test_zero_reward_forgets_all_log_weight_differences():
    s = Exp3Selector(3, gamma=0.3, discount=0.5, kind="discounted_exp3")
    s.log_weights[:] = [-4, -2, 0]
    s.update(1, 0, s.probabilities()[1])
    np.testing.assert_array_equal(s.log_weights, [-2, -1, 0])


def test_log_shift_invariance_including_discount():
    s, t = [Exp3Selector(3, discount=0.7, kind="discounted_exp3") for _ in range(2)]
    s.log_weights[:] = [-5, -2, 0]
    t.log_weights[:] = s.log_weights + 40
    for _ in range(8):
        np.testing.assert_allclose(s.probabilities(), t.probabilities(), atol=1e-14)
        s.update(1, 0.2, s.probabilities()[1])
        t.update(1, 0.2, t.probabilities()[1])


def test_reset_schedule_does_not_reset_networks():
    agent = build_agent(config(kind="reset_exp3", reset_interval=2), 3, 2, 9)
    initial = agent.committee.state_dict()
    for _ in range(2):
        d = agent.act(np.array([0.3, 0.4, -0.2]))
        agent.observe(d.token, 1)
    np.testing.assert_array_equal(agent.selectors[0].log_weights, 0)
    assert not np.array_equal(initial["groups"][0]["w1"], agent.committee.groups[0]["w1"])


def test_discount_one_is_original_pathwise():
    original = build_agent(config(), 3, 4, 5)
    extension = build_agent(config(kind="discounted_exp3", discount=1), 3, 4, 5)
    rng = np.random.default_rng(18)
    for _ in range(150):
        x, rewards = rng.normal(size=3), rng.integers(0, 2, 4)
        a, b = original.act(x), extension.act(x)
        assert a == b
        original.observe(a.token, rewards[a.action])
        extension.observe(b.token, rewards[b.action])
        assert_nested_equal(original.committee.state_dict(), extension.committee.state_dict())
        np.testing.assert_array_equal(
            original.selectors[0].log_weights, extension.selectors[0].log_weights
        )


def test_grouped_backprop_matches_independent_pytorch_autograd():
    torch = pytest.importorskip("torch")
    committee = Committee(
        3,
        3,
        {"hidden_sizes": [2, 5], "learning_rates": [0.01, 0.2], "bias": True},
        np.random.default_rng(8),
    )
    x, action, reward, propensity = np.array([0.3, -0.8, 0.4]), 1, 0.0, 0.07
    before = committee.state_dict()
    expected = copy.deepcopy(before)
    for g in expected["groups"]:
        for model in range(len(g["rates"])):
            tensors = {
                key: torch.tensor(g[key][model, action], dtype=torch.float64, requires_grad=True)
                for key in ("w1", "w2", "b1", "b2")
            }
            h = torch.sigmoid(torch.tensor(x) @ tensors["w1"] + tensors["b1"])
            pred = torch.sigmoid(h @ tensors["w2"] + tensors["b2"])
            loss = 0.5 * (pred - reward) ** 2 / propensity
            loss.backward()
            for key, tensor in tensors.items():
                g[key][model, action] -= g["rates"][model] * tensor.grad.numpy()
    committee.update(x, action, reward, propensity)
    for actual, wanted, old in zip(
        committee.groups, expected["groups"], before["groups"], strict=True
    ):
        for key in ("w1", "w2", "b1", "b2"):
            np.testing.assert_allclose(actual[key], wanted[key], rtol=1e-13, atol=1e-15)
            np.testing.assert_array_equal(actual[key][:, [0, 2]], old[key][:, [0, 2]])
        for j in range(len(actual["rates"])):
            assert not np.array_equal(actual["w1"][j, action], old["w1"][j, action])


def test_opposing_models_use_actual_exploration_propensity_for_every_update():
    cfg = {
        "name": "neuralbandit2",
        "action_exploration": 0.2,
        "committee": {"hidden_sizes": [2], "learning_rates": [0.01, 0.1]},
    }
    agent = build_agent(cfg, 2, 2, 5)
    group = agent.committee.groups[0]
    group["w1"][:] = 0.2
    group["w2"][:] = [[[0.5, 0.5], [-0.5, -0.5]], [[-0.5, -0.5], [0.5, 0.5]]]
    x = np.array([0.3, 0.4])
    assert list(agent.committee.predict_all(x).argmax(axis=1)) == [0, 1]

    class FixedChoice:
        def __init__(self, chosen):
            self.chosen = chosen

        def choice(self, _count, p):
            assert np.sum(p) == pytest.approx(1)
            return self.chosen

    agent.selector_rng = FixedChoice(0)
    agent.action_rng = FixedChoice(1)
    old = agent.committee.state_dict()
    decision = agent.act(x)
    assert decision.action_propensity == pytest.approx(0.1)
    expected = copy.deepcopy(old)
    # Independent scalar chain rule: both networks use p=.1, although the
    # unselected model would have assigned this action p=.9.
    for model, rate in enumerate(group["rates"]):
        w1, w2 = old["groups"][0]["w1"][model, 1], old["groups"][0]["w2"][model, 1]
        hidden = 1 / (1 + np.exp(-(x @ w1)))
        prediction = 1 / (1 + np.exp(-(hidden @ w2)))
        delta = (prediction - 1) * prediction * (1 - prediction) / 0.1
        expected["groups"][0]["w2"][model, 1] -= rate * delta * hidden
        expected["groups"][0]["w1"][model, 1] -= rate * np.outer(
            x, delta * w2 * hidden * (1 - hidden)
        )
    agent.observe(decision.token, 1.0)
    for key in ("w1", "w2"):
        np.testing.assert_allclose(group[key], expected["groups"][0][key], atol=1e-15)
        np.testing.assert_array_equal(group[key][:, 0], old["groups"][0][key][:, 0])


def test_importance_update_expectation_matches_finite_difference_full_loss():
    c = Committee(2, 3, {"hidden_sizes": [2], "learning_rates": [0.1]}, np.random.default_rng(5))
    x, rewards, p = np.array([0.2, -0.6]), np.array([1.0, 0.0, 1.0]), np.array([0.8, 0.1, 0.1])
    # Enumerate actual observations; expected parameter update for network/action 2.
    expected_gradient = sum(
        p[a] * (c.gradients(x, a, rewards[a], p[a])[0]["w1"][0, 1, 0] if a == 2 else 0)
        for a in range(3)
    )
    weights = c.groups[0]["w1"]
    original, epsilon = weights[0, 2, 1, 0], 1e-6

    def full_loss():
        return 0.5 * np.square(c.predict_model(0, x) - rewards).sum()

    weights[0, 2, 1, 0] = original + epsilon
    plus = full_loss()
    weights[0, 2, 1, 0] = original - epsilon
    minus = full_loss()
    weights[0, 2, 1, 0] = original
    assert expected_gradient == pytest.approx((plus - minus) / (2 * epsilon), abs=1e-10)


@pytest.mark.parametrize(
    "name",
    ["neuralbandit2", "neuralbandit3", "linucb", "discounted_linucb", "linear_cts", "banditron"],
)
def test_checkpoint_resume_and_diagnostics_do_not_change_policy(name):
    cfg = config(name, kind="discounted_exp3", half_life_rounds=20)
    a = build_agent(cfg, 3, 3, 48)
    b = build_agent(cfg, 3, 3, 48)
    rng = np.random.default_rng(2)
    stream = [(rng.normal(size=3), rng.integers(0, 2, 3)) for _ in range(35)]
    for index, (x, r) in enumerate(stream):
        state_before = a.state_dict()
        diagnostic = a.diagnostics(x)
        assert_nested_equal(a.state_dict(), state_before)
        assert diagnostic["predictions"].shape[1] == 3
        assert np.isfinite(diagnostic["predictions"]).all()
        da, db = a.act(x), b.act(x)
        assert da == db
        if index == 12:
            c = build_agent(cfg, 3, 3, 9999)
            c.load_state_dict(b.state_dict())  # Also supports pending-decision checkpoint.
            b = c
        a.observe(da.token, r[da.action])
        b.observe(db.token, r[db.action])
        assert_nested_equal(a.state_dict(), b.state_dict())


def test_chosen_reward_only_and_context_copy():
    a, b = [build_agent(config(), 2, 3, 2) for _ in range(2)]
    x = np.array([0.2, 0.7])
    da, db = a.act(x), b.act(x.copy())
    x[:] = 900  # Caller mutation must not mutate cached context.
    a.observe(da.token, 0)
    b.observe(db.token, 0)
    assert_nested_equal(a.state_dict(), b.state_dict())


def test_token_and_reward_errors_do_not_mutate_state():
    a = build_agent(config(), 2, 3, 2)
    with pytest.raises(ValueError):
        a.observe(0, 1)
    d = a.act(np.array([0.2, 0.7]))
    original = a.state_dict()
    with pytest.raises(RuntimeError):
        a.act(np.zeros(2))
    for token, reward in [
        (d.token + 1, 1),
        (d.token, np.nan),
        (d.token, -1),
        (d.token, 2),
        (True, 1),
    ]:
        with pytest.raises((ValueError, TypeError)):
            a.observe(token, reward)
        assert_nested_equal(a.state_dict(), original)
    a.observe(d.token, 1)
    with pytest.raises(ValueError):
        a.observe(d.token, 1)


def test_nb3_all_action_selectors_receive_shared_observed_reward():
    a = build_agent(config("neuralbandit3"), 2, 3, 9)
    decision = a.act(np.array([0.1, 0.4]))
    cache = copy.deepcopy(a.pending)
    a.observe(decision.token, 1)
    for k, s in enumerate(a.selectors):
        expected = np.zeros(a.committee.num_models)
        expected[cache["chosen_models"][k]] = s.eta / cache["chosen_model_probabilities"][k]
        expected -= expected.max()
        np.testing.assert_allclose(s.log_weights, expected)


@pytest.mark.parametrize(
    "bad",
    [{"discount": 0}, {"gamma": 0}, {"kind": "unknown"}, {"kind": "reset_exp3"}, {"discount": 0.9}],
)
def test_invalid_selector_config_rejected(bad):
    with pytest.raises(ValueError):
        Exp3Selector(3, **bad)

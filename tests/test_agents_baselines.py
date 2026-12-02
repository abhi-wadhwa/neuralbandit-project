import numpy as np
import pytest

from neuralbandit.agents import build_agent


def test_linucb_inverse_matches_direct_ridge_fit():
    a = build_agent({"name": "linucb", "regularization": 0.7, "alpha": 0.5}, 3, 2, 7)
    cov = np.repeat((0.7 * np.eye(3))[None], 2, axis=0)
    b = np.zeros((2, 3))
    rng = np.random.default_rng(12)
    for _ in range(80):
        x = rng.normal(size=3)
        inv = np.linalg.inv(cov)
        theta = np.einsum("kij,kj->ki", inv, b)
        score = theta @ x + 0.5 * np.sqrt(np.einsum("i,kij,j->k", x, inv, x))
        d = a.act(x)
        assert d.action == score.argmax()
        reward = float(rng.integers(2))
        a.observe(d.token, reward)
        cov[d.action] += np.outer(x, x)
        b[d.action] += reward * x
        np.testing.assert_allclose(a.inv_cov, np.linalg.inv(cov), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(a.b, b)


def test_discounted_matrices_match_exact_weighted_history():
    cfg = {"name": "discounted_linucb", "regularization": 1.3, "discount": 0.8, "alpha": 0.3}
    a = build_agent(cfg, 2, 3, 6)
    history = []
    rng = np.random.default_rng(4)
    for step in range(20):
        x, r = rng.normal(size=2), float(rng.integers(2))
        d = a.act(x)
        a.observe(d.token, r)
        history.append((d.action, x, r))
        V = np.repeat((1.3 * np.eye(2))[None], 3, axis=0)
        V2, b = V.copy(), np.zeros((3, 2))
        for time, (arm, context, reward) in enumerate(history):
            factor = 0.8 ** (step - time)
            V[arm] += factor * np.outer(context, context)
            V2[arm] += factor**2 * np.outer(context, context)
            b[arm] += factor * reward * context
        np.testing.assert_allclose(a.V, V, rtol=1e-12)
        np.testing.assert_allclose(a.V2, V2, rtol=1e-12)
        np.testing.assert_allclose(a.b, b, rtol=1e-12)
        probe = rng.normal(size=2)
        z = np.linalg.solve(V, np.repeat(probe[None, :, None], 3, axis=0)).squeeze(-1)
        mean, var = a._moments(probe)
        np.testing.assert_allclose(mean, np.sum(z * b, axis=1))
        np.testing.assert_allclose(var, np.einsum("ki,kij,kj->k", z, V2, z))


def test_discount_one_reduces_to_disjoint_linucb():
    a = build_agent({"name": "linucb", "alpha": 0.4}, 3, 3, 12)
    b = build_agent({"name": "discounted_linucb", "alpha": 0.4, "discount": 1.0}, 3, 3, 12)
    rng = np.random.default_rng(4)
    for _ in range(50):
        x, rewards = rng.normal(size=3), rng.integers(2, size=3)
        da, db = a.act(x), b.act(x)
        assert da.action == db.action
        a.observe(da.token, rewards[da.action])
        b.observe(db.token, rewards[db.action])


def test_banditron_update_is_unbiased_perceptron():
    # Enumerate played labels and verify update expected over its exploration.
    from neuralbandit.agents.base import Decision

    x = np.array([0.3, 0.7])
    p = np.array([0.8, 0.1, 0.1])
    expected = np.zeros((3, 2))
    for arm in range(3):
        a = build_agent({"name": "banditron", "action_exploration": 0.3}, 2, 3, 7)
        a.pending = {"decision": Decision(arm, None, p[arm], None, 0), "context": x, "greedy": 0}
        a.observe(0, int(arm == 2))
        expected += p[arm] * a.weights
    target = np.zeros((3, 2))
    target[2] += x
    target[0] -= x
    np.testing.assert_allclose(expected, target)


def test_single_model_agent_requires_single_config():
    with pytest.raises(ValueError):
        build_agent({"name": "neuralbandit1", "committee": {"hidden_sizes": [2, 3]}}, 2, 3, 0)


def test_full_feedback_never_required_by_baselines():
    for name in ("linucb", "discounted_linucb", "linear_cts", "banditron"):
        a = build_agent({"name": name}, 2, 3, 0)
        decision = a.act(np.array([1.0, 0.0]))
        a.observe(decision.token, 0.0)
        assert a.pending is None


@pytest.mark.parametrize("name", ["linucb", "discounted_linucb", "linear_cts"])
def test_intercept_learns_constant_rewards_and_resumes_pending_observation(name):
    cfg = {"name": name, "fit_intercept": True, "discount": 0.99, "v": 0.5}
    agent = build_agent(cfg, 2, 2, 7)
    zero = np.zeros(2)
    actions = []
    for _ in range(150):
        decision = agent.act(zero)
        agent.observe(decision.token, float(decision.action == 1))
        actions.append(decision.action)
    assert sum(actions[-50:]) >= 40
    assert agent.diagnostics(zero)["predictions"][0, 1] > 0.9
    assert agent.b.shape == (2, 3)
    decision = agent.act(zero)
    resumed = build_agent(cfg, 2, 2, 999)
    resumed.load_state_dict(agent.state_dict())
    for current in (agent, resumed):
        current.observe(decision.token, 1.0)
    for _ in range(20):
        left, right = agent.act(zero), resumed.act(zero)
        assert left == right
        agent.observe(left.token, float(left.action == 1))
        resumed.observe(right.token, float(right.action == 1))
        np.testing.assert_array_equal(agent.b, resumed.b)


@pytest.mark.parametrize("name", ["linucb", "discounted_linucb", "linear_cts"])
def test_reference_linear_features_do_not_add_intercept_by_default(name):
    agent = build_agent({"name": name}, 2, 2, 7)
    assert agent.b.shape == (2, 2)
    for _ in range(5):
        decision = agent.act(np.zeros(2))
        assert decision.action == 0
        agent.observe(decision.token, 1.0)
    np.testing.assert_array_equal(agent.b, 0)


def test_cts_projected_moments_and_action_distribution_match_parameter_sampling():
    agent = build_agent({"name": "linear_cts", "v": 0.7}, 3, 2, 8)
    covariance = np.array(
        [
            [[0.7, 0.2, -0.1], [0.2, 0.5, 0.1], [-0.1, 0.1, 0.8]],
            [[0.3, -0.1, 0.05], [-0.1, 0.8, 0.2], [0.05, 0.2, 0.6]],
        ]
    )
    agent.inv_cov[:] = covariance
    agent.b[:] = [[0.4, -0.2, 0.3], [-0.5, 0.2, 0.8]]
    x = np.array([0.5, -0.4, 0.8])
    means, variances = agent._moments(x)
    rng = np.random.default_rng(123)
    projected = np.stack(
        [
            rng.multivariate_normal(cov @ b, agent.v**2 * cov, 60000) @ x
            for cov, b in zip(covariance, agent.b, strict=True)
        ],
        axis=1,
    )
    np.testing.assert_allclose(projected.mean(axis=0), means, atol=0.01)
    np.testing.assert_allclose(projected.var(axis=0), agent.v**2 * variances, rtol=0.02)
    direct_frequency = np.mean(projected.argmax(axis=1) == 1)
    selected = []
    for _ in range(8000):
        selected.append(agent.act(x).action)
        # Deliberately freeze the posterior for this sampling-law oracle.
        agent.pending = None
    assert np.mean(selected) == pytest.approx(direct_frequency, abs=0.025)

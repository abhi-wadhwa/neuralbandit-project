"""Read-only checkpoint probes and exact finite-outcome estimator audit.

Run from repository root: .venv/Scripts/python.exe artifacts/review/algorithm_diagnostics.py
This is retrospective mechanism diagnosis, not held-out method evaluation.
"""
from pathlib import Path
import json

import numpy as np
from neuralbandit.agents import build_agent
from neuralbandit.checkpoint import load_checkpoint


def exact_variance_audit():
    q = np.array([0.1, 0.3, 0.6])
    greedy = np.array([0, 1, 1])
    epsilon, actions = 0.005, 3
    policies = np.full((3, actions), epsilon / actions)
    policies[np.arange(3), greedy] += 1 - epsilon
    p = q @ policies
    reward = np.array([0.2, 0.8, 0.1])
    gradient = np.array([0.2, -0.3, 0.4])
    probability, original_gradient, marginal_gradient, original_selector, shared_selector = [], [], [], [], []
    for model in range(3):
        for action in range(actions):
            probability.append(q[model] * policies[model, action])
            grad = np.zeros(actions)
            grad[action] = gradient[action] / policies[model, action]
            original_gradient.append(grad)
            grad = np.zeros(actions)
            grad[action] = gradient[action] / p[action]
            marginal_gradient.append(grad)
            score = np.zeros(3)
            score[model] = reward[action] / q[model]
            original_selector.append(score)
            shared_selector.append(reward[action] * policies[:, action] / p[action])
    joint = np.asarray(probability)
    def stats(samples):
        samples = np.asarray(samples)
        mean = joint @ samples
        centered = samples - mean
        covariance = (centered.T * joint) @ centered
        return mean, covariance
    results = {"q": q.tolist(), "expert_policies": policies.tolist(), "action_probabilities": p.tolist()}
    for label, first, second in [("gradient", original_gradient, marginal_gradient),
                                  ("selector", original_selector, shared_selector)]:
        mean_first, cov_first = stats(first)
        mean_second, cov_second = stats(second)
        np.testing.assert_allclose(mean_first, mean_second, atol=1e-14)
        eigenvalues = np.linalg.eigvalsh(cov_first - cov_second)
        assert eigenvalues.min() >= -1e-12
        results[label] = {"mean": mean_first.tolist(), "original_variance": np.diag(cov_first).tolist(),
                          "rao_blackwell_variance": np.diag(cov_second).tolist(),
                          "covariance_improvement_eigenvalues": eigenvalues.tolist()}
    return results


def saturation_probes():
    rows = []
    for summary_path in sorted(Path("runs/final/pilot").rglob("summary.json")):
        summary = json.loads(summary_path.read_text())
        cfg = summary["config"]
        if cfg["agent"]["name"] != "neuralbandit2":
            continue
        agent = build_agent(cfg["agent"], cfg["environment"]["context_dim"], cfg["environment"]["num_actions"], 0)
        checkpoint = load_checkpoint(summary_path.parent / "checkpoint.pt")
        agent.load_state_dict(checkpoint["agent"])
        probes = np.random.default_rng(987654).uniform(-1, 1, (512, agent.context_dim))
        predictions = np.stack([agent.committee.predict_all(x) for x in probes])
        q = agent.selectors[0].probabilities()
        specs = agent.committee.model_specs
        for rate in sorted({rate for _, rate in specs}):
            indices = [i for i, (_, lr) in enumerate(specs) if lr == rate]
            values = predictions[:, indices]
            rows.append({"run_id": summary["run_id"], "algorithm": summary["algorithm"],
                         "seed": summary["seed"], "rounds": summary["horizon"], "learning_rate": rate,
                         "fraction_predictions_outside_1e3": float(np.mean((values < 1e-3) | (values > 1-1e-3))),
                         "fraction_predictions_outside_1e6": float(np.mean((values < 1e-6) | (values > 1-1e-6))),
                         "selector_mass": float(q[indices].sum())})
    return rows


if __name__ == "__main__":
    result = {"status": "retrospective_mechanism_diagnostic_not_method_evaluation",
              "variance_audit": exact_variance_audit(), "saturation_probes": saturation_probes()}
    destination = Path("artifacts/review/algorithm_diagnostics.json")
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["variance_audit"], indent=2))
    for rate in (0.01, 0.1, 1.0):
        subset = [row for row in result["saturation_probes"] if row["learning_rate"] == rate]
        print("rate", rate, "runs", len(subset), "mean strict saturation", np.mean([x["fraction_predictions_outside_1e6"] for x in subset]))

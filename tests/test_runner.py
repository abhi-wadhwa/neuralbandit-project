import copy
import json

import numpy as np
import pandas as pd
import pytest

from neuralbandit.checkpoint import load_checkpoint
from neuralbandit.config import RunConfig
from neuralbandit.runner import change_event_metrics, execute_run, execute_sweep


def small_config(**changes):
    raw = dict(
        experiment="test",
        track="smoke",
        seeds=[17],
        horizon=200,
        environment=dict(
            name="synthetic",
            label="toy",
            family="abrupt",
            context_dim=4,
            num_actions=3,
            change_rounds=[100],
            reward="bernoulli_linear",
        ),
        agent=dict(
            name="neuralbandit2",
            label="nb2_original",
            committee=dict(hidden_sizes=[2, 4], learning_rates=[0.1]),
        ),
        logging=dict(interval=20, checkpoint_interval=100, full_round_trace=True, diagnostics=True),
    )
    raw.update(changes)
    return RunConfig.model_validate(raw).model_dump(mode="json", exclude_none=True)


def compare_tree(left, right):
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            compare_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            compare_tree(a, b)
    else:
        assert left == right


def test_checkpoint_resume_exact(tmp_path):
    config = small_config()
    whole = execute_run(config, tmp_path / "whole")
    partial = execute_run(config, tmp_path / "resumed", stop_after=55)
    assert partial["status"] == "paused"
    resumed = execute_run(config, tmp_path / "resumed", resume=True)
    assert whole["cumulative_reward"] == resumed["cumulative_reward"]
    assert whole["cumulative_regret"] == resumed["cumulative_regret"]
    for key in (
        "expected_cumulative_reward",
        "dynamic_oracle_expected_reward",
        "best_fixed_action_expected_reward",
        "uniform_policy_expected_reward",
        "expected_action_totals",
        "network_ips_diagnostics",
    ):
        assert whole[key] == resumed[key]
    assert whole["expected_cumulative_reward"] == pytest.approx(
        whole["dynamic_oracle_expected_reward"] - whole["cumulative_regret"]
    )
    a = tmp_path / "whole" / whole["run_id"]
    b = tmp_path / "resumed" / resumed["run_id"]
    compare_tree(
        load_checkpoint(a / "checkpoint.pt")["agent"], load_checkpoint(b / "checkpoint.pt")["agent"]
    )
    assert (a / "trace.csv").read_bytes() == (b / "trace.csv").read_bytes()
    left = pd.read_csv(a / "metrics.csv").drop(columns="elapsed_seconds")
    right = pd.read_csv(b / "metrics.csv").drop(columns="elapsed_seconds")
    pd.testing.assert_frame_equal(left, right)
    assert (left["selector_entropy_round"] < left["round"]).all()
    with np.load(a / "diagnostics.npz") as ad, np.load(b / "diagnostics.npz") as bd:
        for key in ad.files:
            np.testing.assert_array_equal(ad[key], bd[key])


def test_diagnostics_do_not_change_actions(tmp_path):
    config = small_config()
    first = execute_run(config, tmp_path / "yes")
    config["logging"]["diagnostics"] = False
    second = execute_run(config, tmp_path / "no")
    assert first["cumulative_reward"] == second["cumulative_reward"]
    assert (tmp_path / "yes" / first["run_id"] / "trace.csv").read_bytes() == (
        tmp_path / "no" / second["run_id"] / "trace.csv"
    ).read_bytes()


def test_completed_run_never_overwritten_and_data_revalidated(tmp_path, monkeypatch):
    from neuralbandit import environments

    config = small_config()
    completed = execute_run(config, tmp_path)
    with pytest.raises(FileExistsError):
        execute_run(config, tmp_path)
    assert execute_run(config, tmp_path, resume=True) == completed
    original = environments.build_environment

    class Changed:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def manifest(self):
            return {**self.inner.manifest(), "data_changed": True}

    monkeypatch.setattr(environments, "build_environment", Changed)
    with pytest.raises(ValueError, match="data changed"):
        execute_run(config, tmp_path, resume=True)


def test_nonpositive_stop_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        execute_run(small_config(), tmp_path, stop_after=0)


def test_sweep_manifest_and_report_integration(tmp_path):
    from neuralbandit.analysis import generate_report, verify_report

    configs = []
    for seed in [1, 2]:
        original = small_config(seeds=[seed])
        discounted = copy.deepcopy(original)
        discounted["agent"].update(label="nb2_discounted")
        discounted["agent"]["selector"].update(kind="discounted_exp3", half_life_rounds=20.0)
        configs.extend([original, discounted])
    summaries = execute_sweep(configs, tmp_path / "runs")
    assert len(summaries) == 4
    manifest = json.loads((tmp_path / "runs" / "sweep_manifest.json").read_text())
    assert manifest["status"] == "completed"
    generate_report([tmp_path / "runs"], tmp_path / "report")
    assert verify_report(tmp_path / "report")["valid"]
    for seed in [1, 2]:
        paired = [s for s in summaries if s["seed"] == seed]
        assert paired[0]["data_hash"] == paired[1]["data_hash"]


def test_recovery_censoring_and_post_change_window():
    rewards = np.ones(11000)
    rewards[5000:6000] = 0
    regret = 1 - rewards
    event = change_event_metrics(rewards, regret, [5000], 11000, True)[0]
    assert event["post_change_regret"] == 1000
    assert event["recovery_round"] == 9000
    assert event["recovery_time"] == 4000
    assert not event["recovery_censored"]
    censored = change_event_metrics(rewards, regret, [5000, 8000], 11000, True)[0]
    assert censored["recovery_censored"]
    assert censored["post_change_window_rounds"] == 3000


def test_seed_environment_changes_independently_from_algorithm(tmp_path):
    config = small_config()
    first = execute_run(config, tmp_path / "original")
    other = copy.deepcopy(config)
    other["agent"].update(name="linucb", label="linucb")
    second = execute_run(other, tmp_path / "linear")
    assert first["data_hash"] == second["data_hash"]


def test_installed_package_identity_tracks_code_and_dependencies(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import neuralbandit.runner as runner

    package = tmp_path / "site-packages" / "neuralbandit"
    package.mkdir(parents=True)
    module = package / "runner.py"
    module.write_text("version = 1\n")
    monkeypatch.setattr(runner, "__file__", str(module))
    monkeypatch.setattr(runner, "ROOT", tmp_path / "unrelated")
    distributions = [SimpleNamespace(metadata={"Name": "numpy"}, version="2.0")]
    monkeypatch.setattr(runner.importlib.metadata, "distributions", lambda: distributions)
    first = runner.code_identity()
    assert first == runner.code_identity()
    assert first["git_revision"] is None
    module.write_text("version = 2\n")
    second = runner.code_identity()
    assert first["code_hash"] != second["code_hash"]
    distributions[0].version = "2.1"
    assert second["code_hash"] != runner.code_identity()["code_hash"]


def test_v3_normalized_bce_step_metrics_resume_exactly(tmp_path):
    config = small_config()
    config["agent"]["importance_weighting"] = "normalized_marginal"
    config["agent"]["committee"].update(
        hidden_bias=True,
        output_bias=False,
        bias_initialization="zero",
        loss="binary_cross_entropy",
        loss_scale=0.25,
        track_update_norms=True,
    )
    full = execute_run(config, tmp_path / "full")
    execute_run(config, tmp_path / "resume", stop_after=55)
    resumed = execute_run(config, tmp_path / "resume", resume=True)
    assert full["network_ips_diagnostics"] == resumed["network_ips_diagnostics"]
    assert full["network_step_diagnostics"] == resumed["network_step_diagnostics"]
    trace = pd.read_csv(tmp_path / "full" / full["run_id"] / "trace.csv")
    np.testing.assert_allclose(trace.network_update_scale, 1 / 3)
    weights = trace.network_update_scale / trace.network_update_propensity
    assert full["network_ips_diagnostics"]["sum"] == pytest.approx(weights.sum())
    assert full["network_step_diagnostics"]["max_l2_per_model"]

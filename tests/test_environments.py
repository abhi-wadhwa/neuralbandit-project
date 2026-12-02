"""World determinism, preprocessing boundaries, and information-isolation tests."""

from __future__ import annotations

import gzip
import zipfile

import numpy as np
import pytest

from neuralbandit.data import CoverTypeEncoder
from neuralbandit.data.covtype import prepare_covtype
from neuralbandit.data.manifests import file_sha256
from neuralbandit.environments import build_environment
from neuralbandit.environments.base import change_schedule
from neuralbandit.environments.covtype_stream import CoverTypeEnvironment


def synthetic(family="stationary", **kwargs):
    return {"name": "synthetic", "family": family, "context_dim": 4, "num_actions": 3, **kwargs}


@pytest.mark.parametrize("family", ["stationary", "abrupt", "gradual", "irregular"])
def test_synthetic_indexing_is_deterministic_and_order_independent(family):
    cfg = synthetic(family, drift_interval=25, gradual_width=5)
    first = build_environment(cfg, 100, 7)
    second = build_environment(cfg, 100, 7)
    for t in [17, 1, 99, 17, 0, 25, 50]:
        a, b = first.round(t), second.round(t)
        np.testing.assert_array_equal(a.context, b.context)
        np.testing.assert_array_equal(a.potential_rewards, b.potential_rewards)
        np.testing.assert_array_equal(a.expected_rewards, b.expected_rewards)
    assert first.manifest() == second.manifest()
    assert first.manifest()["data_hash"] == second.manifest()["data_hash"]


def test_actions_cannot_change_world_and_mutating_records_cannot_corrupt_world():
    env = build_environment(synthetic(), 100, 4)
    original = env.round(9)
    modified = env.round(9)
    with pytest.raises(ValueError):
        modified.context[0] = 5
    # Even explicitly making a returned copy writable cannot mutate the environment.
    modified.context.setflags(write=True)
    modified.context[:] = 5
    modified.expected_rewards.setflags(write=True)
    modified.expected_rewards[:] = 0
    recovered = env.round(9)
    np.testing.assert_array_equal(recovered.context, original.context)
    np.testing.assert_array_equal(recovered.expected_rewards, original.expected_rewards)


def test_manifest_is_defensive_copy():
    env = build_environment(synthetic("abrupt", change_rounds=[20]), 40, 4)
    copied = env.manifest()
    copied["change_rounds"].append(21)
    copied["parameters"][0]["bias"][0] = 999
    assert env.manifest()["change_rounds"] == [20]
    assert env.manifest()["parameters"][0]["bias"][0] != 999


def test_different_seed_changes_exogenous_data():
    a = build_environment(synthetic(), 50, 4)
    b = build_environment(synthetic(), 50, 5)
    assert a.manifest()["data_hash"] != b.manifest()["data_hash"]
    assert not np.array_equal(a.round(0).context, b.round(0).context)


def test_change_boundary_is_first_changed_zero_based_round():
    env = build_environment(synthetic("abrupt", change_rounds=[10, 20]), 30, 4)
    assert env.round(9).regime_id == 0
    assert env.round(10).regime_id == 1
    assert env.round(10).is_change
    assert not env.round(11).is_change
    assert env.round(20).regime_id == 2


def test_reward_probabilities_and_potential_rewards_are_valid():
    env = build_environment(synthetic("irregular"), 300, 4)
    for t in range(300):
        row = env.round(t)
        assert row.context.shape == (4,)
        assert row.potential_rewards.shape == row.expected_rewards.shape == (3,)
        assert np.isfinite(row.expected_rewards).all()
        assert np.all((row.expected_rewards > 0) & (row.expected_rewards < 1))
        assert set(row.potential_rewards) <= {0, 1}


def test_gradual_transition_matches_target_after_width():
    common = {"change_rounds": [10], "gradual_width": 4}
    gradual = build_environment(synthetic("gradual", **common), 30, 8)
    abrupt = build_environment(synthetic("abrupt", **common), 30, 8)
    np.testing.assert_array_equal(
        gradual.round(8).expected_rewards, abrupt.round(8).expected_rewards
    )
    assert not np.array_equal(gradual.round(10).expected_rewards, abrupt.round(10).expected_rewards)
    np.testing.assert_array_equal(
        gradual.round(13).expected_rewards, abrupt.round(13).expected_rewards
    )


def test_explicit_schedules_reject_invalid_inputs():
    for changes in ([0], [30], [15, 10], [10, 10], [1.2], [True]):
        with pytest.raises(ValueError):
            build_environment(synthetic("abrupt", change_rounds=changes), 30, 8)
    with pytest.raises(ValueError):
        build_environment(synthetic("stationary", change_rounds=[10]), 30, 8)
    with pytest.raises(ValueError):
        build_environment(synthetic("gradual", change_rounds=[10, 12], gradual_width=4), 30, 8)


def test_irregular_schedule_dwell_and_reproducibility():
    config = {"family": "irregular", "irregular_min_dwell": 7, "irregular_max_dwell": 11}
    x = change_schedule(config, 200, 7)
    np.testing.assert_array_equal(x, change_schedule(config, 200, 7))
    dwell = np.diff(np.r_[0, x])
    assert np.all((dwell >= 7) & (dwell <= 11))


@pytest.mark.parametrize("t", [-1, 10, 1.5, True])
def test_round_bounds(t):
    env = build_environment(synthetic(), 10, 7)
    with pytest.raises(ValueError):
        env.round(t)


def raw_fixture(n=100):
    x = np.zeros((n, 54), dtype=np.float32)
    x[:, :10] = np.arange(n)[:, None]
    x[:, 10] = 1
    x[:, 14] = 1
    return x, (np.arange(n) % 7).astype(np.uint8), {"array_file_sha256": "test-data-hash"}


def test_encoder_shape_onehot_and_original_binary_features():
    x, _, _ = raw_fixture()
    encoder = CoverTypeEncoder().fit(x)
    transformed = encoder.transform(x)
    assert transformed.shape == (100, 94)
    assert transformed.dtype == np.uint8
    np.testing.assert_array_equal(transformed[:, :50].reshape(100, 10, 5).sum(axis=2), 1)
    np.testing.assert_array_equal(transformed[:, 50:], x[:, 10:])


def test_quantile_ties_keep_94_columns_and_go_to_upper_bin():
    x, _, _ = raw_fixture()
    x[:, :10] = 1
    encoder = CoverTypeEncoder().fit(x)
    result = encoder.transform(x)
    assert result.shape == (100, 94)
    assert result[0, 4] == 1
    assert result[0, :4].sum() == 0
    assert encoder.manifest()["duplicate_boundaries"] == "preserve_empty_bins"


def test_encoder_bins_use_frozen_calibration_only():
    x, _, _ = raw_fixture()
    encoder = CoverTypeEncoder().fit(x[:20])
    before = encoder.cut_points.copy()
    evaluation = x[20:].copy()
    evaluation[:, :10] *= 1000
    result = encoder.transform(evaluation)
    np.testing.assert_array_equal(before, encoder.cut_points)
    assert np.all(result[:, 4] == 1)


def test_covtype_disjoint_partition_wraparound_and_label_rotation(monkeypatch):
    monkeypatch.setattr(
        "neuralbandit.environments.covtype_stream.load_covtype", lambda _: raw_fixture()
    )
    config = {
        "name": "covtype",
        "family": "abrupt",
        "change_rounds": [90],
        "calibration_fraction": 0.1,
        "start_offset": 0,
    }
    env = CoverTypeEnvironment(config, 100, 13, "extension")
    assert len(set(env.calibration_indices) & set(env.stream_indices)) == 0
    assert len(env.calibration_indices) == 10
    assert len(env.stream_indices) == 90
    np.testing.assert_array_equal(env.round(0).context, env.round(90).context)
    np.testing.assert_array_equal(
        np.roll(env.round(0).potential_rewards, 1), env.round(90).potential_rewards
    )
    np.testing.assert_array_equal(env.round(90).expected_rewards, env.round(90).potential_rewards)
    assert env.manifest()["preprocessing_fit_scope"] == "disjoint_calibration_partition"
    assert env.manifest()["regret_definition"] == "covtype_perfect_label_mistakes"


def test_covtype_reference_transductive_scope_is_explicit(monkeypatch):
    monkeypatch.setattr(
        "neuralbandit.environments.covtype_stream.load_covtype", lambda _: raw_fixture()
    )
    env = CoverTypeEnvironment({"name": "covtype"}, 100, 13, "reference")
    assert len(env.calibration_indices) == len(env.stream_indices) == 100
    assert env.manifest()["preprocessing_fit_scope"] == "all_contexts_transductive_reference"


def test_covtype_split_is_shared_across_agent_seeds(monkeypatch):
    monkeypatch.setattr(
        "neuralbandit.environments.covtype_stream.load_covtype", lambda _: raw_fixture()
    )
    a = CoverTypeEnvironment({"name": "covtype"}, 100, 13)
    b = CoverTypeEnvironment({"name": "covtype"}, 100, 14)
    np.testing.assert_array_equal(a.calibration_indices, b.calibration_indices)
    assert a.manifest()["preprocessing_sha256"] == b.manifest()["preprocessing_sha256"]
    assert not np.array_equal(a.stream_indices, b.stream_indices)


def test_cover_type_rejects_misleading_dimensions_and_unsupported_gradual(monkeypatch):
    monkeypatch.setattr(
        "neuralbandit.environments.covtype_stream.load_covtype", lambda _: raw_fixture()
    )
    for cfg in (
        {"context_dim": 20},
        {"num_actions": 3},
        {"family": "gradual"},
        {"calibration_fraction": 0.0},
    ):
        with pytest.raises(ValueError):
            CoverTypeEnvironment(cfg, 100, 13)


def test_data_preparation_roundtrip_and_corruption_detection(tmp_path, monkeypatch):
    monkeypatch.setattr("neuralbandit.data.covtype.EXPECTED_ROWS", 14)
    x, y, _ = raw_fixture(14)
    values = np.column_stack([x.astype(np.int32), y.astype(np.int32) + 1])
    csv_text = "\n".join(",".join(str(v) for v in row) for row in values)
    with zipfile.ZipFile(tmp_path / "covertype.zip", "w") as archive:
        archive.writestr("covtype.data.gz", gzip.compress(csv_text.encode()))
    manifest = prepare_covtype(tmp_path, download=False)
    assert manifest["rows"] == 14
    assert manifest["label_mapping"]["1"] == 0
    assert manifest["array_file_sha256"] == file_sha256(tmp_path / "covtype_raw.npz")
    with np.load(tmp_path / "covtype_raw.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["x"], x)
        np.testing.assert_array_equal(data["y"], y)
    assert prepare_covtype(tmp_path, download=False) == manifest
    with (tmp_path / "covtype_raw.npz").open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_covtype(tmp_path, download=False)


def test_data_preparation_does_not_download_when_offline(tmp_path):
    with pytest.raises(FileNotFoundError, match="run data prepare"):
        prepare_covtype(tmp_path, download=False)


def test_every_covtype_build_rechecks_raw_array_file(tmp_path, monkeypatch):
    monkeypatch.setattr("neuralbandit.data.covtype.EXPECTED_ROWS", 14)
    x, y, _ = raw_fixture(14)
    values = np.column_stack([x.astype(np.int32), y.astype(np.int32) + 1])
    csv_text = "\n".join(",".join(str(v) for v in row) for row in values)
    with zipfile.ZipFile(tmp_path / "covertype.zip", "w") as archive:
        archive.writestr("covtype.data.gz", gzip.compress(csv_text.encode()))
    prepare_covtype(tmp_path, download=False)
    cfg = {"name": "covtype", "data_dir": str(tmp_path), "calibration_fraction": 0.5}
    initial = build_environment(cfg, 10, 4)
    repeated = build_environment(cfg, 10, 4)
    assert initial.manifest()["environment_sha256"] == repeated.manifest()["environment_sha256"]
    with (tmp_path / "covtype_raw.npz").open("ab") as stream:
        stream.write(b"corrupted after previous environment")
    with pytest.raises(ValueError, match="checksum mismatch"):
        build_environment(cfg, 10, 4)


def test_invalid_archive_cannot_be_mistaken_for_covtype(tmp_path):
    with zipfile.ZipFile(tmp_path / "covertype.zip", "w") as archive:
        archive.writestr("unrelated.txt", "no data")
    with pytest.raises(ValueError, match="exactly one"):
        prepare_covtype(tmp_path, download=False)

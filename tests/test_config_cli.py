import copy
import json

import pytest
import yaml
from pydantic import ValidationError
from test_runner import small_config

from neuralbandit.cli import freeze_selection, main
from neuralbandit.config import RunConfig, resolve_configs
from neuralbandit.runner import execute_sweep


def test_config_strict_types_and_unknown_fields():
    raw = small_config()
    for key, value in [("horzion", 100), ("horizon", True), ("horizon", 2.5), ("seeds", [True])]:
        invalid = copy.deepcopy(raw)
        invalid[key] = value
        with pytest.raises(ValidationError):
            RunConfig.model_validate(invalid)


def test_reference_requires_audited_horizon():
    raw = small_config(track="smoke")
    raw.update(track="reference")
    with pytest.raises(ValidationError, match="audited"):
        RunConfig.model_validate(raw)


def test_config_expands_variants_and_seeds(tmp_path):
    raw = small_config(seeds=[0, 1])
    raw["variants"] = [
        dict(label="a", overrides={}),
        dict(label="b", overrides=dict(agent=dict(name="linucb"))),
    ]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    configs = resolve_configs(path)
    assert len(configs) == 4
    assert {c["agent"]["label"] for c in configs} == {"a", "b"}
    raw["variants"].append(raw["variants"][0])
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="duplicate"):
        resolve_configs(path)


def test_freeze_is_complete_immutable_and_validated(tmp_path):
    configs = []
    for seed in [10, 11]:
        for name, half_life in [("slow", 100), ("fast", 10)]:
            config = small_config(track="tuning", seeds=[seed], tuning_group="nb2_discounted")
            config["agent"]["label"] = name
            config["agent"]["selector"].update(
                kind="discounted_exp3", half_life_rounds=float(half_life)
            )
            configs.append(config)
    execute_sweep(configs, tmp_path / "tuning")
    output = tmp_path / "selection.json"
    selected = freeze_selection(tmp_path / "tuning", output)
    assert selected["status"] == "frozen"
    assert selected["tuning_seeds"] == [10, 11]
    assert "nb2_discounted" in selected["selections"]
    with pytest.raises(FileExistsError):
        freeze_selection(tmp_path / "tuning", output)
    summary_path = next((tmp_path / "tuning").glob("*/summary.json"))
    summary = json.loads(summary_path.read_text())
    summary["data_hash"] = "altered"
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="matched environments"):
        freeze_selection(tmp_path / "tuning", tmp_path / "invalid.json")


def test_cli_invalid_config_returns_failure(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("unknown: true")
    assert main(["run", "--config", str(path), "--output", str(tmp_path / "runs")]) == 1


def test_selection_requires_explicit_matching_key(tmp_path):
    raw = small_config()
    raw["variants"] = [
        {"label": "renamed_method", "selection_key": "nb2_discounted", "overrides": {}}
    ]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    unresolved = resolve_configs(path)[0]
    assert not unresolved["selection_applied"]
    assert main(["run", "--config", str(path), "--output", str(tmp_path / "runs")]) == 1
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"status": "frozen", "selections": {}}))
    with pytest.raises(ValueError, match="lacks required group"):
        resolve_configs(path, selection)
    chosen = copy.deepcopy(raw["agent"])
    chosen["selector"].update(kind="discounted_exp3", half_life_rounds=30.0)
    selection.write_text(
        json.dumps({"status": "frozen", "selections": {"nb2_discounted": {"agent": chosen}}})
    )
    resolved = resolve_configs(path, selection)[0]
    assert resolved["selection_applied"]
    assert resolved["agent"]["label"] == "renamed_method"
    assert resolved["agent"]["selector"]["half_life_rounds"] == 30.0
    assert resolved["selection_hash"]


def test_unselected_control_does_not_claim_selection_provenance(tmp_path):
    raw = small_config()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"status": "frozen", "selections": {}}))
    control = resolve_configs(path, selection)[0]
    assert not control["selection_applied"]
    assert "selection_hash" not in control

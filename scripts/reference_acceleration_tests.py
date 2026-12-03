"""Deterministic equivalence gates for the separate NB3 execution launcher."""

import hashlib
import json
from pathlib import Path

import numpy as np
from reference_acceleration_probe import build, equal, optimized_act, optimized_observe

from neuralbandit.agents.neuralbandit import NeuralBanditAgent

ROOT = Path(__file__).resolve().parents[1]
records = []
for name in ["neuralbandit2", "neuralbandit3"]:
    config = build(1).config
    config["name"] = name
    left = NeuralBanditAgent(config, 94, 7, 930001)
    right = NeuralBanditAgent(config, 94, 7, 930001)
    rng = np.random.default_rng(930002)
    for i in range(400):
        x = rng.integers(0, 2, 94).astype(float)
        a = left.act(x)
        b = optimized_act(right, x)
        assert a == b and equal(left.pending, right.pending)
        reward = float(rng.integers(0, 2))
        left.observe(a.token, reward)
        optimized_observe(right, b.token, reward)
        if i == 199:
            restored = NeuralBanditAgent(config, 94, 7, 930099)
            restored.load_state_dict(right.state_dict())
            right = restored
    assert equal(left.state_dict(), right.state_dict())
    records.append({"agent": name, "rounds": 400, "restored_at": 200, "bitwise_equal": True})
out = ROOT / "runs/reference_acceleration_tests"
out.mkdir(exist_ok=True)
report = {
    "tests": records,
    "shim_sha256": hashlib.sha256(
        Path(__file__).with_name("reference_acceleration_probe.py").read_bytes()
    ).hexdigest(),
    "test_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))

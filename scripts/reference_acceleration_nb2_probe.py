"""Test gradient-buffer reuse separately; never patch the active reference backend."""

import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from reference_acceleration_probe import build, equal
from threadpoolctl import threadpool_limits

from neuralbandit.agents.committee import Committee
from neuralbandit.agents.neuralbandit import NeuralBanditAgent

ORIGINAL_UPDATE = Committee.update


def inplace_update(self, x, action, reward, propensity, gradient_scale=1.0):
    gradients = self.gradients(x, action, reward, propensity, gradient_scale)
    update_norms = []
    with np.errstate(over="raise", invalid="raise"):
        for g, grad in zip(self.groups, gradients, strict=True):
            rates = g["rates"]
            if self.track_update_norms:
                squared = np.einsum("mdh,mdh->m", grad["w1"], grad["w1"], optimize=False)
                squared += np.einsum("mh,mh->m", grad["w2"], grad["w2"], optimize=False)
                if self.hidden_bias:
                    squared += np.einsum("mh,mh->m", grad["b1"], grad["b1"], optimize=False)
                if self.output_bias:
                    squared += grad["b2"] ** 2
                update_norms.append(rates * np.sqrt(squared))
            np.multiply(rates[:, None, None], grad["w1"], out=grad["w1"])
            np.subtract(g["w1"][:, action], grad["w1"], out=g["w1"][:, action])
            np.multiply(rates[:, None], grad["w2"], out=grad["w2"])
            np.subtract(g["w2"][:, action], grad["w2"], out=g["w2"][:, action])
            if self.hidden_bias:
                np.multiply(rates[:, None], grad["b1"], out=grad["b1"])
                np.subtract(g["b1"][:, action], grad["b1"], out=g["b1"][:, action])
            if self.output_bias:
                np.multiply(rates, grad["b2"], out=grad["b2"])
                np.subtract(g["b2"][:, action], grad["b2"], out=g["b2"][:, action])
            if not all(np.isfinite(g[key][:, action]).all() for key in ("w1", "w2", "b1", "b2")):
                raise FloatingPointError("nonfinite network parameters (no clipping applied)")
    if self.track_update_norms:
        self.last_update_norms = np.concatenate(update_norms)


def agent(seed):
    config = build(1).config
    config["name"] = "neuralbandit2"
    return NeuralBanditAgent(config, 94, 7, seed)


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "runs/reference_acceleration_nb2_probe"
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(930100)
    contexts = rng.integers(0, 2, (128, 94)).astype(float)
    rewards = rng.integers(0, 2, 128).astype(float)
    a = agent(930101)
    b = copy.deepcopy(a)
    with threadpool_limits(limits=1):
        for t in range(1000):
            x, r = contexts[t % 128], rewards[t % 128]
            da, db = a.act(x), b.act(x)
            assert da == db and equal(a.pending, b.pending)
            a.observe(da.token, r)
            Committee.update = inplace_update
            try:
                b.observe(db.token, r)
            finally:
                Committee.update = ORIGINAL_UPDATE
        assert equal(a.state_dict(), b.state_dict())
        timings = []
        for candidate in [False, True, True, False, False, True]:
            a = agent(930102)
            Committee.update = inplace_update if candidate else ORIGINAL_UPDATE
            start = perf_counter()
            try:
                for t in range(5000):
                    decision = a.act(contexts[t % 128])
                    a.observe(decision.token, rewards[t % 128])
            finally:
                Committee.update = ORIGINAL_UPDATE
            timings.append({"buffer_reuse": candidate, "seconds": perf_counter() - start})
    report = {
        "scope": "Isolated buffer-reuse profile; never deployed to current experiments",
        "bitwise_equal_rounds": 1000,
        "timings": timings,
        "speedup": np.mean([r["seconds"] for r in timings if not r["buffer_reuse"]])
        / np.mean([r["seconds"] for r in timings if r["buffer_reuse"]]),
    }
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

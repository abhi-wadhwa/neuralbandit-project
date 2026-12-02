"""Seed-level uncertainty; observations within a run are never replicates."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    baseline: dict[int, float],
    candidate: dict[int, float],
    *,
    bootstrap_samples: int = 10000,
    confidence: float = 0.95,
    seed: int = 1729,
    require_identical_seeds: bool = True,
) -> dict:
    """Candidate minus baseline, resampling paired *whole-run* differences.

    A single pair has a point estimate but no interval. Missing pairs are an
    error by default; callers must explicitly opt in to incomplete analysis.
    """
    if not 0 < confidence < 1 or bootstrap_samples < 100:
        raise ValueError("Require 0 < confidence < 1 and >=100 bootstrap samples")
    if require_identical_seeds and set(baseline) != set(candidate):
        raise ValueError("Paired comparison requires identical seed sets")
    common = sorted(set(baseline) & set(candidate))
    if not common:
        raise ValueError("No paired seeds")
    diffs = np.asarray([candidate[s] - baseline[s] for s in common], dtype=float)
    if not np.isfinite(diffs).all():
        raise ValueError("Paired differences must be finite")
    interval = None
    if len(common) >= 2:
        rng = np.random.default_rng(seed)
        means = np.empty(bootstrap_samples)
        # Bound temporary allocation for large replication sets.
        for start in range(0, bootstrap_samples, 1000):
            stop = min(start + 1000, bootstrap_samples)
            idx = rng.integers(0, len(diffs), size=(stop - start, len(diffs)))
            means[start:stop] = diffs[idx].mean(axis=1)
        tail = (1 - confidence) / 2
        interval = np.quantile(means, [tail, 1 - tail]).tolist()
    return {
        "n_pairs": len(common),
        "seeds": common,
        "differences": diffs.tolist(),
        "mean_difference": float(diffs.mean()),
        "confidence": confidence,
        "confidence_interval": interval,
        "bootstrap_samples": bootstrap_samples if interval is not None else 0,
        "bootstrap_seed": seed,
        "unit": "paired whole run (seed)",
        "excluded_baseline_seeds": sorted(set(baseline) - set(common)),
        "excluded_candidate_seeds": sorted(set(candidate) - set(common)),
    }


def describe(values: list[float]) -> dict:
    if not values or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty collection of finite values")
    a = np.asarray(values, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else None,
        "min": float(a.min()),
        "max": float(a.max()),
    }

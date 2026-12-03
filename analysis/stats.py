"""Statistical utilities: bootstrap CIs, paired contrasts, crossover estimator, Holm correction, W/T/L regime map."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, ci_level: float = 0.95, seed: int = 42) -> tuple[float, float, float]:
    """Percentile bootstrap mean and (lo, hi) confidence interval over independent seeds."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = 1.0 - ci_level
    return float(arr.mean()), float(np.percentile(means, 100.0 * alpha / 2.0)), float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))


def first_crossover(ns: np.ndarray, oriented_diffs: np.ndarray) -> float:
    """Linearly interpolate the first sign change of oriented_diffs(N) (positive = PA-SPS better)."""
    for i in range(len(ns) - 1):
        d1, d2 = float(oriented_diffs[i]), float(oriented_diffs[i + 1])
        if (d1 > 0.0 and d2 < 0.0) or (d1 < 0.0 and d2 > 0.0):
            return float(ns[i] + (0.0 - d1) * (ns[i + 1] - ns[i]) / (d2 - d1))
        if d1 == 0.0:
            return float(ns[i])
    return float("nan")


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def wtl_verdict(ci_lo: float, ci_hi: float, higher_is_better: bool = True) -> str:
    """Win / Tie / Loss verdict from paired 95% CI on (PA-SPS - baseline)."""
    if higher_is_better:
        return "W" if ci_lo > 0.0 else ("L" if ci_hi < 0.0 else "T")
    return "W" if ci_hi < 0.0 else ("L" if ci_lo > 0.0 else "T")

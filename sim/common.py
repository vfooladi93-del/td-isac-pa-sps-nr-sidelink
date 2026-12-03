# Paper mapping: Frozen Table III configuration loader and deterministic per-stream RNG seeding.
"""Shared utilities: configuration loading, hashing, seeded RNG streams, units, bootstrap CIs."""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import zlib
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
_CRC_CACHE: dict[str, int] = {}
_BASE_CFG_CACHE: dict[str, dict] = {}


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    p_str = str(Path(path) if path else (ROOT / "config" / "base.yaml"))
    base = _BASE_CFG_CACHE.get(p_str)
    if base is None:
        with open(p_str) as fh:
            base = yaml.safe_load(fh)
        _BASE_CFG_CACHE[p_str] = base
    cfg = copy.deepcopy(base)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def stream(seed: int, name: str, *idx: int) -> np.random.Generator:
    """Independent, reproducible generator for (seed, purpose, indices)."""
    crc = _CRC_CACHE.get(name)
    if crc is None:
        crc = zlib.crc32(name.encode())
        _CRC_CACHE[name] = crc
    key = [int(seed), crc] + [int(i) for i in idx]
    return np.random.default_rng(np.random.SeedSequence(key))


def db2lin(x):
    return 10.0 ** (np.asarray(x, dtype=float) / 10.0)


def lin2db(x):
    return 10.0 * np.log10(np.asarray(x, dtype=float))


def dbm2mw(x):
    return db2lin(x)


def bootstrap_ci(vals, n_boot: int = 2000, seed: int = 12345) -> tuple[float, float, float]:
    """Compute sample mean and 95% bootstrap confidence interval (mean, lo, hi)."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    m = float(arr.mean())
    if arr.size == 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return m, float(lo), float(hi)


def paired_diff(a, b, higher_is_better: bool = True, n_boot: int = 2000, seed: int = 12345) -> dict:
    """Compute paired difference d = a - b with bootstrap 95% CI and fraction of pairs improved."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    d = a_arr[mask] - b_arr[mask]
    if d.size == 0:
        return dict(mean=np.nan, ci_lo=np.nan, ci_hi=np.nan, frac_better=np.nan, n_pairs=0)
    m, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    better = (d > 0.0) if higher_is_better else (d < 0.0)
    return dict(mean=m, ci_lo=lo, ci_hi=hi, frac_better=float(better.mean()), n_pairs=int(d.size))


def machine_info() -> dict:
    info = dict(python=platform.python_version(), machine=platform.machine(), processor=platform.processor(),
                system=platform.platform(), numpy=np.__version__)
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info

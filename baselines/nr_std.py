# Paper mapping: NR-Std baseline (5G NR Mode 2 sensing-based SPS, Sec. V-A, Eqs. 24-25).
"""NR-Std: standard sensing-based Mode 2 SPS (manuscript Eqs. 24-25 and 3GPP 20% rule C4).

Supports two fairness modes required by Gate 2 C4:
  (a) Manuscript form (``nr_std_20pct_rule=False``):
      Exclude resources sensed above theta_busy over K_sense superframes (within R_SL);
      choose uniformly at random among all surviving candidates.
  (b) 3GPP-compliant form (``nr_std_20pct_rule=True``, Molina-Masegosa et al. 2019 Sec. II):
      Start at threshold theta_busy; exclude Stage 1 busy resources (decoded SCI within
      R_SL above threshold). If fewer than 20% of the pool remain, raise the threshold in
      +3 dB steps until at least 20% of the pool survive. Then rank the surviving candidates
      by their window-mean sensed RSSI energy (measured across all transmitters over K_sense)
      and choose uniformly at random from the lowest-RSSI 20% of the pool.
"""
from __future__ import annotations

import math
import numpy as np


def select_from_pool(sim, i: int, pool: np.ndarray) -> int:
    pool_idx = np.flatnonzero(pool)
    if pool_idx.size == 0:
        return -1

    use_3gpp = bool(sim.cfg["mac"].get("nr_std_20pct_rule", False)) or (
        sim.method in ("NR-Std (b)", "NR-Std-3GPP", "NR-Std-20pct")
    )

    if use_3gpp:
        target_k = max(1, int(math.ceil(0.20 * pool_idx.size - 1e-9)))
        n = min(sim.n_hist, sim.K)
        if n == 0:
            cidx = pool_idx
        else:
            thr_db = 0.0
            # Use Stage 1 in-range RSSI history if stored, otherwise busy bitmap
            stage1_rssi = getattr(sim, "rssi_in_range", None)
            while True:
                thr_val = sim.thr_busy * (10.0 ** (thr_db / 10.0))
                if stage1_rssi is not None:
                    busy = (stage1_rssi[:n, i, :] > thr_val).any(0)
                else:
                    busy = sim.busy[:n, i, :].any(0) if thr_db == 0.0 else (sim._raw_rssi_window(i, n) > thr_val).any(0)
                cand = pool & ~busy
                cidx = np.flatnonzero(cand)
                if cidx.size >= target_k or thr_db >= 60.0:
                    break
                thr_db += 3.0
            if cidx.size == 0:
                cidx = pool_idx
            if cidx.size > target_k:
                # Rank survivors by average RSSI energy over K_sense and pick lowest 20% of pool
                mean_rssi = sim.local_mean_rssi_all(i, cidx)
                # Random tie-breaking jitter (scaled well below thermal noise)
                jitter = sim.mac_rng.uniform(0.0, 1e-22, size=cidx.size)
                order = np.argsort(mean_rssi + jitter, kind="mergesort")
                cidx = cidx[order[:target_k]]
        return int(cidx[sim.mac_rng.integers(cidx.size)])

    cand = pool & ~sim.local_window_any(i)
    cidx = np.flatnonzero(cand)
    if cidx.size == 0:
        return -1
    return int(cidx[sim.mac_rng.integers(cidx.size)])


def select(sim, i: int) -> int:
    return select_from_pool(sim, i, sim.sps_pool)

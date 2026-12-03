"""ORIGINAL two-state relay surrogate, Eqs. (41)-(51) of the manuscript.

Kept verbatim for regression and side-by-side comparison only.  Known issues
(working plan Sec. 2, items 1-4; reviewer R2.2):
  * Eq. (47) rho = a / (pi * p_succ) simplifies to 1 + a(1-p)/p >= 1 for every
    a > 0, so the "rho << 1" light-load reading is impossible.
  * Eq. (51) uses T_slot per communication epoch; pi/a <= 1/p_succ, so the
    per-hop delay is bounded by T_slot / p_succ (about 1.05 ms at p = 0.95).
  * p_fail,eff = pi * p_fail,base is a per-epoch quantity, not a per-packet
    delivery-failure probability.
"""
from __future__ import annotations

import numpy as np


def two_state(a_inj, p_succ, T_slot_ms=1.0):
    """a_inj, p_succ: arrays over hops h = 1..H (per communication epoch)."""
    a_inj = np.atleast_1d(np.asarray(a_inj, float))
    p_succ = np.broadcast_to(np.atleast_1d(np.asarray(p_succ, float)), a_inj.shape)
    H = a_inj.size
    out = dict(a=np.zeros(H), pi=np.zeros(H), mu=np.zeros(H), rho=np.zeros(H), pfail_eff=np.zeros(H))
    mu_prev = 0.0                                                     # mu^(0) = 0
    for h in range(H):
        a_fwd = mu_prev if h > 0 else 0.0                             # Eq. (42)
        a = 1.0 - (1.0 - a_inj[h]) * (1.0 - a_fwd)                    # Eq. (43)
        ps = p_succ[h]                                                # Eq. (44)
        pi = a / (a + ps * (1.0 - a)) if a > 0 else 0.0               # Eq. (45)
        mu = pi * ps                                                  # Eq. (46)
        rho = a / mu if mu > 0 else np.nan                            # Eq. (47)
        pf = pi * (1.0 - ps)                                          # Eq. (48)
        out["a"][h], out["pi"][h], out["mu"][h], out["rho"][h], out["pfail_eff"][h] = a, pi, mu, rho, pf
        mu_prev = mu
    out["P_E"] = 1.0 - np.prod(1.0 - out["pfail_eff"])               # Eq. (50)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["D_ms"] = T_slot_ms * np.nansum(np.where(out["a"] > 0, out["pi"] / out["a"], 0.0))   # Eq. (51)
    return out


def a_inj_eq41(alpha_relay, N_bar, lam_relay, M):
    """Eq. (41)."""
    return min(1.0, alpha_relay * N_bar * lam_relay / M)

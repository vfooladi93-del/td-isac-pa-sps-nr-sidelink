"""ORIGINAL objective J(x), Eq. (53)/(62)-(63), evaluated literally.

J = lambda1 * D(x) + lambda2 * P(E) - lambda3 * sum_i log Rbar_i(x),
Rbar_i = M(x)/N_s * W * E[log2(1 + SINR_i)]          (Eq. 52), W in Hz.

The manuscript gives no unit for D (seconds or ms), no log base for log Rbar
and no reference rate, so J's scale is not identified (OQ-21).  With W = 20 MHz
the rate term is O(10^2) per vehicle-set and dominates the other terms by
orders of magnitude; the literal J is therefore negative and decreasing in M.
This module reports every term separately so the scale problem is visible.
"""
from __future__ import annotations

import numpy as np


def J_literal(D_s, P_E, mean_se_per_vehicle, M, Ns, W_Hz, lam=(1.0, 0.5, 0.5), log=np.log):
    se = np.asarray(mean_se_per_vehicle, float)
    se = se[np.isfinite(se) & (se > 0)]
    R = M / Ns * W_Hz * se
    rate_term = float(np.sum(log(R)))
    J = lam[0] * D_s + lam[1] * P_E - lam[2] * rate_term
    return dict(J=J, D_term=lam[0] * D_s, PE_term=lam[1] * P_E, rate_term=-lam[2] * rate_term,
                n_vehicles=int(se.size))

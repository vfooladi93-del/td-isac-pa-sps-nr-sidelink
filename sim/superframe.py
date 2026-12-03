# Paper mapping: Superframe TD-ISAC slot pattern representation and C2 AoI-gap feasibility (Sec. III-B, Eq. 5).
"""TD-ISAC superframe structure (Sec. III-A, IV-A, IV-D).

x[j] = 1 -> communication slot, x[j] = 0 -> TD-ISAC slot (Eq. 3).
"""
from __future__ import annotations

import math

import numpy as np


def pattern_from_tdisac(slots, Ns: int) -> np.ndarray:
    x = np.ones(Ns, dtype=np.int8)
    x[np.asarray(list(slots), int)] = 0
    return x


def uniform_pattern(Q: int, Ns: int, offset: int = 0) -> np.ndarray:
    """Q approximately uniformly spaced TD-ISAC slots (Fixed-Split)."""
    if Q == 0:
        return np.ones(Ns, np.int8)
    idx = (offset + np.floor(np.arange(Q) * Ns / Q)).astype(int) % Ns
    return pattern_from_tdisac(idx, Ns)


def counts(x):
    M = int(np.sum(x))
    return M, len(x) - M


def cyclic_max_gap_slots(x) -> float:
    """Eq. (6) divided by T_slot.  Returns inf when Q = 0."""
    q = np.flatnonzero(np.asarray(x) == 0)
    if q.size == 0:
        return math.inf
    gaps = np.diff(np.concatenate([q, [q[0] + len(x)]]))
    return float(gaps.max())


def Q_min_count(T_SF_ms, Delta_AoI_ms):
    """Eq. (54): count-level lower bound (ceil)."""
    return int(math.ceil(T_SF_ms / Delta_AoI_ms - 1e-12))


def max_integer_gap(Delta_AoI_ms, T_slot_ms):
    """Largest permissible integer slot gap under (C2): floor(Delta/T)."""
    return int(math.floor(Delta_AoI_ms / T_slot_ms + 1e-12))


def Q_min_exact(Ns, Delta_AoI_ms, T_slot_ms):
    """Exact minimum number of TD-ISAC slots for which some placement meets (C2)."""
    g = max_integer_gap(Delta_AoI_ms, T_slot_ms)
    if g <= 0:
        return None                     # empty feasible set for every Q
    return int(math.ceil(Ns / g))


def feasible(x, Delta_AoI_ms, T_slot_ms, M_range=None):
    ok = cyclic_max_gap_slots(x) * T_slot_ms <= Delta_AoI_ms + 1e-9
    if M_range is not None:
        M, _ = counts(x)
        ok = ok and (M_range[0] <= M <= M_range[1])
    return bool(ok)

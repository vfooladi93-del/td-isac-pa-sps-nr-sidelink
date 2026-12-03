# Paper mapping: CooSPS (20%-floor and no-floor) cooperative 2-hop baseline (Nikooroo et al., MedComNet 2024).
"""CooSPS: cooperative Mode 2(a) extension of Nikooroo et al. (MedComNet 2024).

From the paper (Sec. III): each transmitting node includes in its SCI the
reservation information of its neighbours, collected during the sensing window
associated with its previous transmission; receivers then avoid those
resources, which propagates occupancy information up to two hops.

Variants supported (Gate 7c):
  - CooSPS (no-floor, A-COO-3): excludes own + 2-hop cooperative union; falls back
    to own-sensing candidates only when 0 candidates remain.
  - CooSPS-20pct (20% candidate floor, 3GPP Mode 2(a) Sec. 8.1.4): enforces a
    minimum candidate-set size of ceil(0.20 * |pool|). If own + cooperative
    exclusion leaves fewer than 20% of pool candidates, cooperative exclusions
    are relaxed by adding back the lowest-RSSI (or random if tied) own-available
    candidates until |cand| >= ceil(0.20 * |pool|), preventing herding collapse
    under heavy congestion.
"""
from __future__ import annotations

import math
import numpy as np


def select(sim, i):
    pool = sim.sps_pool
    own = sim.local_window_any(i)
    n = min(sim.n_hist, sim.K)
    coop = np.zeros(sim.R, bool)
    for k in range(n):
        senders = np.flatnonzero(sim.dec_ring[k][:, i])
        senders = senders[senders != i]
        if senders.size:
            coop |= sim.excl_snap[k][senders].any(0)

    cand_own = pool & ~own
    cand = cand_own & ~coop

    if sim.method == "CooSPS-20pct":
        min_cands = max(1, int(math.ceil(0.20 * int(pool.sum()))))
        if int(cand.sum()) < min_cands:
            own_idx = np.flatnonzero(cand_own)
            if own_idx.size <= min_cands:
                cand = cand_own
            else:
                # Keep all strictly 2-hop free candidates, then top up from own-free
                # cooperatively excluded candidates using lowest local mean RSSI (if available)
                # or uniform random tie-breaking up to 20% of pool
                free_2hop = np.flatnonzero(cand)
                need = min_cands - free_2hop.size
                coop_only = np.flatnonzero(cand_own & coop)
                if coop_only.size <= need:
                    chosen_extra = coop_only
                elif getattr(sim, "rssi_all", None) is not None and sim.n_hist > 0:
                    mrssi = sim.local_mean_rssi_all(i, coop_only)
                    order = np.argsort(mrssi, kind="mergesort")
                    chosen_extra = coop_only[order[:need]]
                else:
                    chosen_extra = sim.mac_rng.choice(coop_only, size=need, replace=False)
                cidx = np.concatenate([free_2hop, chosen_extra])
                return int(cidx[sim.mac_rng.integers(cidx.size)])

    if not cand.any():
        cand = cand_own                                      # A-COO-3
    cidx = np.flatnonzero(cand)
    if cidx.size == 0:
        return -1
    return int(cidx[sim.mac_rng.integers(cidx.size)])

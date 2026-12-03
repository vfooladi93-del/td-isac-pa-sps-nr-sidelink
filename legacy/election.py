"""ORIGINAL (submitted-version) anchor election, kept for regression only.

Eq. (16) without the blue velocity and hysteresis terms, evaluated over the
ground-truth section set V_{a,s}(t) of Eq. (15).  Reviewer R2.1 identified the
circular dependency: a real vehicle does not know V_{a,s}(t) before
dissemination.  This module therefore reads ground truth by construction and
must never be used by the corrected simulator (see tests/test_oracle_leak.py).

Tie-breaks follow Eq. (17): largest segID, then smallest vehicle ID.
"""
from __future__ import annotations

import numpy as np

LEGACY_READS_GROUND_TRUTH = True


def elect(road, st):
    gsec = st["gsec"]
    nsec = road.n_sections
    anchors = -np.ones(nsec, int)
    segid = road.segid(st["b"], st["lane"], st["m"])
    D = road.pairwise_distance(st["xy"])
    for g in np.unique(gsec):
        mem = np.flatnonzero(gsec == g)
        cost = D[np.ix_(mem, mem)].sum(1)
        best = cost.min()
        tied = mem[np.abs(cost - best) <= 1e-9]
        if tied.size > 1:
            s = segid[tied]
            tied = tied[s == s.max()]
        anchors[g] = int(tied.min())
    return anchors

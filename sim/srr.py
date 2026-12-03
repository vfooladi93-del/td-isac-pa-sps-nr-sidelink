# Paper mapping: Sidelink Reservation Registry (SRR) table maintenance and aging (Sec. III-C, Eq. 21).
"""Vehicle-local SCI cache and Segment-Resource Registry (Eq. 19-21)."""
from __future__ import annotations

import numpy as np


class SciCache:
    """What vehicle v (0..N-1) has decoded directly from transmitter k (0..M-1)'s SCI/CAM."""

    def __init__(self, N: int, M: int | None = None):
        M = N if M is None else int(M)
        self.N = int(N)
        self.M = int(M)
        self.t = np.full((N, M), -np.inf)       # source time (ms)
        self.res = -np.ones((N, M), int)
        self.trem = np.zeros((N, M))            # remaining reservation (SF) at source time
        self.xy = np.zeros((N, M, 2))           # position reported in the CAM
        self.cxy = np.zeros((N, M, 2))          # cached cell centroid of reported position
        self.vel = np.zeros((N, M, 2))          # velocity reported in the CAM
        self.cbr = np.zeros((N, M))
        self.gsec = np.full((N, M), -1, dtype=int)

    def update(self, decoders, u, t_ms, res, trem, xy, vel=None, cxy=None, cbr_u=0.0, gsec_u=-1):
        self.t[decoders, u] = t_ms
        self.res[decoders, u] = res
        self.trem[decoders, u] = trem
        self.xy[decoders, u] = xy
        if cxy is not None:
            self.cxy[decoders, u] = cxy
        if vel is not None:
            self.vel[decoders, u] = vel
        self.cbr[decoders, u] = cbr_u
        if gsec_u >= 0:
            self.gsec[decoders, u] = gsec_u


class Registry:
    def __init__(self, N: int, M: int | None = None):
        M = N if M is None else int(M)
        self.N = int(N)
        self.M = int(M)
        self.stamp = np.full((N, M), -np.inf)
        self.src = np.full((N, M), -np.inf)
        self.bcast_t = np.full((N, M), -np.inf)  # anchor broadcast reception timestamp t_q (ms)
        self.res = -np.ones((N, M), int)
        self.trem = np.zeros((N, M))
        self.xy = np.zeros((N, M, 2))
        self.cxy = np.zeros((N, M, 2))
        self.vel = np.zeros((N, M, 2))
        self.gsec = np.full((N, M), -1, dtype=int)

    def merge(self, receivers, subjects, stamp, src, res, trem, xy=None, cxy=None, vel=None, gsec=None, bcast_t=None):
        """SRR update rule: replace if the incoming timestamp is more recent."""
        if receivers.size == 0 or subjects.size == 0:
            return 0
        sub_stamp = self.stamp[receivers[:, None], subjects[None, :]]
        upd = stamp[None, :] > sub_stamp
        if not upd.any():
            return 0
        if upd.all():
            ix = (receivers[:, None], subjects[None, :])
            self.stamp[ix] = stamp[None, :]
            self.src[ix] = src[None, :]
            if bcast_t is not None:
                self.bcast_t[ix] = float(bcast_t) if np.ndim(bcast_t) == 0 else np.asarray(bcast_t, dtype=float)[None, :]
            else:
                self.bcast_t[ix] = stamp[None, :]
            self.res[ix] = res[None, :]
            self.trem[ix] = trem[None, :]
            if xy is not None:
                self.xy[ix] = xy[None, :, :]
            if cxy is not None:
                self.cxy[ix] = cxy[None, :, :]
            if vel is not None:
                self.vel[ix] = vel[None, :, :]
            if gsec is not None:
                self.gsec[ix] = int(gsec) if np.ndim(gsec) == 0 else np.asarray(gsec, dtype=int)[None, :]
            return int(upd.size)
        rr, cc = np.nonzero(upd)
        R, C = receivers[rr], subjects[cc]
        self.stamp[R, C] = stamp[cc]
        self.src[R, C] = src[cc]
        if bcast_t is not None:
            self.bcast_t[R, C] = float(bcast_t) if np.ndim(bcast_t) == 0 else np.asarray(bcast_t, dtype=float)[cc]
        else:
            self.bcast_t[R, C] = stamp[cc]
        self.res[R, C] = res[cc]
        self.trem[R, C] = trem[cc]
        if xy is not None:
            self.xy[R, C] = xy[cc]
        if cxy is not None:
            self.cxy[R, C] = cxy[cc]
        if vel is not None:
            self.vel[R, C] = vel[cc]
        if gsec is not None:
            self.gsec[R, C] = int(gsec) if np.ndim(gsec) == 0 else np.asarray(gsec, dtype=int)[cc]
        return int(rr.size)

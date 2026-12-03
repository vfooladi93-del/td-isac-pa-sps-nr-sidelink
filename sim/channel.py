# Paper mapping: 3GPP TR 37.885 highway/urban path loss, shadowing, and SINR/PDR reception model (Sec. III-A).
"""Channel model (Sec. III-D, Table III).

Received power (mW) from transmitter k at receiver v in superframe t:
    P[k, v] = Ptx * Gant^2 * PL(d_kv)^-1 * S_kv * |h_kv|^2
with log-normal shadowing S (sigma = 4 dB, Table III) and Rician block fading
|h|^2 (K = 3 dB, Table III).  The path-loss law is unspecified in the
manuscript (OQ-02) and parameterised as log-distance with a free-space
intercept at 1 m.  Shadowing and fading are drawn from method-independent
streams (common random numbers).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .common import db2lin, stream

C_LIGHT = 299_792_458.0


class Channel:
    def __init__(self, cfg: dict):
        p = cfg["phy"]
        self.p = p
        self.fc = p["fc_GHz"] * 1e9
        self.n = p["pathloss_exponent"]
        self.pl0 = p["pathloss_ref_dB_at_1m"]
        if self.pl0 is None:
            self.pl0 = 20 * np.log10(4 * np.pi * self.fc / C_LIGHT)
        self.ptx_dbm = p["Ptx_dBm"]
        self.gant = p["antenna_gain_dBi"]
        self.sigma = p["shadow_sigma_dB"]
        K = db2lin(p["K_rice_dB"])
        self.los_amp = np.sqrt(K / (K + 1.0))
        self.nlos_sd = np.sqrt(1.0 / (2.0 * (K + 1.0)))
        groups = max(1, p["N_sub"] // p["subchannels_per_cam"])
        self.b_unit_hz = cfg["phy"]["W_MHz"] * 1e6 / groups      # bandwidth of one resource unit
        self.noise_dbm = -174.0 + 10 * np.log10(self.b_unit_hz) + p["noise_figure_dB"]
        self.noise_mw = db2lin(self.noise_dbm)
        self.gamma_th = db2lin(p["Gamma_th_dB"])

    def pathloss_db(self, d):
        return self.pl0 + 10.0 * self.n * np.log10(np.maximum(d, 1.0))

    def nominal_rx_dbm(self, d):
        return self.ptx_dbm + 2 * self.gant - self.pathloss_db(d)

    def nominal_rx_mw(self, d):
        """Ptx * G_bar(d): nominal path-loss-only received power (Eq. 71)."""
        return db2lin(self.ptx_dbm + 2 * self.gant - self.pathloss_db(d))

    def shadow_db(self, seed, t, N):
        r = stream(seed, "shadow", t)
        z = r.normal(0.0, self.sigma, (N, N))
        z = np.triu(z, 1)
        return z + z.T

    def fading(self, seed, name, t, N, sub=0):
        r = stream(seed, name, t, N, sub) if name != "fade" else stream(seed, name, t, sub)
        re = self.los_amp + self.nlos_sd * r.standard_normal((N, N))
        im = self.nlos_sd * r.standard_normal((N, N))
        return re * re + im * im

    def rx_power_rows(self, rows, D, shadow_db, seed, t, q):
        """Received power from transmitters ``rows`` only -> (len(rows), N) indexed [k, v]."""
        rows = np.asarray(rows)
        N = D.shape[0]
        fade = _rows_fading(self, seed, t, q, rows, N)
        mkey = (int(seed), int(t), int(N), float(self.n))
        mean_lin = _MEAN_LIN_CACHE.get(mkey)
        if mean_lin is None:
            if len(_MEAN_LIN_CACHE) > 600:
                _MEAN_LIN_CACHE.clear()
            mean_lin = db2lin(self.ptx_dbm + 2 * self.gant - self.pathloss_db(D) + shadow_db)
            _MEAN_LIN_CACHE[mkey] = mean_lin
        P = mean_lin[rows] * fade
        P[np.arange(len(rows)), rows] = 0.0
        return P

    def rx_power(self, D, shadow_db, fade):
        mean_db = self.ptx_dbm + 2 * self.gant - self.pathloss_db(D) + shadow_db
        P = db2lin(mean_db) * fade
        np.fill_diagonal(P, 0.0)
        return P

    def rx_power_cross(self, D_bg_to_fg: np.ndarray, seed: int, t: int) -> np.ndarray:
        """Received power from N_bg background transmitters at N foreground vehicles -> (N_bg, N)."""
        N_bg, N = D_bg_to_fg.shape
        r_sh = stream(seed, "shadow_bg", t)
        sh = r_sh.normal(0.0, self.sigma, (N_bg, N))
        r_fd = stream(seed, "fade_bg", t)
        re = self.los_amp + self.nlos_sd * r_fd.standard_normal((N_bg, N))
        im = self.nlos_sd * r_fd.standard_normal((N_bg, N))
        fade = re * re + im * im
        mean_db = self.ptx_dbm + 2 * self.gant - self.pathloss_db(D_bg_to_fg) + sh
        return db2lin(mean_db) * fade


_ANCH_FADE_CACHE: dict[tuple[int, int, int, int, int], np.ndarray] = {}
_MEAN_LIN_CACHE: dict[tuple[int, int, int, float], np.ndarray] = {}


def _rows_fading(ch, seed, t, q, rows, N):
    if len(_ANCH_FADE_CACHE) > 50000:
        _ANCH_FADE_CACHE.clear()
    out = np.empty((len(rows), N))
    for k, a in enumerate(rows):
        key = (int(seed), int(t), int(q), int(a), int(N))
        v = _ANCH_FADE_CACHE.get(key)
        if v is None:
            r = stream(seed, "fade_anch", t, q, int(a))
            re = ch.los_amp + ch.nlos_sd * r.standard_normal(N)
            im = ch.nlos_sd * r.standard_normal(N)
            v = re * re + im * im
            _ANCH_FADE_CACHE[key] = v
        out[k] = v
    return out


def qfunc(z):
    return ndtr(-np.asarray(z))

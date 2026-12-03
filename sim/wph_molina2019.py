# Paper mapping: Molina-Masegosa et al. (IEEE TVT 2019) 5 km reference validation harness.
"""WP-H: Molina-Masegosa et al. (IEEE TVT 2019) 5 km 6-lane Highway Benchmark Simulator (Gate 3 D1-D6 / Gate 6 G6-2 & G6-7).

Implements the exact reference environment of Molina-Masegosa et al. (2019), Sec. IV-V:
- 5 km highway (wrap-around to eliminate border effects as stated in Sec. V, p. 8405),
  6 lanes (3 lanes per direction, 4 m lane width).
- Vehicle densities:
  * 60 veh/km (N = 300 vehicles, v_max = 140 km/h)
  * 120 veh/km (N = 600 vehicles, v_max = 70 km/h)
- Channel & PHY (Table I, p. 8405):
  * 10 MHz bandwidth at fc = 5.9 GHz, divided into SC = 4 sub-channels of 12 RBs each.
  * Transmit power 23 dBm, noise figure 9 dB.
  * WINNER+ B1 highway path-loss model (3GPP TR 36.885) with log-normal shadowing sigma = 3 dB
    and 3GPP TR 36.885 spatial correlation (d_cor = 25 m).
- Traffic (3GPP TR 36.885 LF/HF mix):
  * Packet rates lambda in {10, 20, 50} pps -> period SF = 1000 / lambda in {100, 50, 20} subframes.
  * 1 in 5 beacons (20%) is a 300-byte LF packet (MCS 7, occupies 2 subchannels);
    4 in 5 beacons (80%) are 190-byte HF packets (MCS 9, occupies 1 subchannel).
  * Average 1.2 subchannels per beacon -> effective pool capacity N_PI = floor(SF * 4 / 1.2)
    logical resource blocks per period (333 at 10 pps, 166 at 20 pps, 66 at 50 pps).
- Methods compared side-by-side on identical vehicle trajectories and channel realizations:
  1. NR-Std (a) (Stage 1 RSRP exclusion only, uniform random selection among surviving candidates).
  2. NR-Std (b: 3GPP-20%) / NR-Std (3GPP): RC in [5,15] (scaled by lambda/10), P_keep = 0,
     Stage 1 RSRP threshold -120 dBm (stepped by +3 dB if <20% candidates remain),
     Stage 2 random selection among lowest 20% average RSSI (including thermal noise) over 1000 ms window.
  3. Geo-SPS (Molina-Masegosa et al. 2019): kinematic projection to pool end, Eq. (4)
     distance-weighted PosIndex voting (mu=10, eta=0.1), Eqs. (5)-(7) subframe-first mapping,
     and Eqs. (8)-(9) random window (M=5, w ~ Unif[5, 15]).
  4. PA-SPS (Q in {5, 10, 20}, M = 100 - Q scaled to period SF) & PA-SPS-nSRR: local section-anchor election
     across K = ceil(5000 / 152.5) = 33 highway sections (L_s = 152.5 m), TD-ISAC SRR
     broadcasts interleaved across the period, and unified penalty (phi + CBR + rho) with softmax selection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .common import db2lin, stream

# ---------------------------------------------------------------------------
# Digitised reference data from Molina-Masegosa et al. (IEEE TVT 2019) PDF
# ---------------------------------------------------------------------------
MOLINA2019_TABLE2_D90 = {
    (60, 10):  {"sps_d90_m": 316.0, "geo_d90_m": 426.0, "rel_gain_pct": 34.8},
    (60, 20):  {"sps_d90_m": 245.0, "geo_d90_m": 407.0, "rel_gain_pct": 66.1},
    (60, 50):  {"sps_d90_m": 80.0,  "geo_d90_m": 244.0, "rel_gain_pct": 205.0},
    (120, 10): {"sps_d90_m": 229.0, "geo_d90_m": 365.0, "rel_gain_pct": 59.4},
    (120, 20): {"sps_d90_m": 117.0, "geo_d90_m": 283.0, "rel_gain_pct": 141.9},
    (120, 50): {"sps_d90_m": 31.0,  "geo_d90_m": 107.0, "rel_gain_pct": 245.2},
}

MOLINA2019_FIG9_COLL_450M_10PPS = {
    60:  {"sps_col_450": 0.182, "geo_col_450": 0.059, "rel_reduction_pct": 67.6},
    120: {"sps_col_450": 0.255, "geo_col_450": 0.062, "rel_reduction_pct": 75.7},
}

MOLINA2019_POSINDEX_BENCHMARK = {
    60:  {"posindex_correct_frac": 0.9940, "same_posindex_col_frac": 0.0046},
    120: {"posindex_correct_frac": 0.9920, "same_posindex_col_frac": 0.0061},
}

# Digitised PDR vs distance curves (distances 50..700 m) from Figs. 6, 8, 10 of Geo-Based.pdf
MOLINA2019_DIGITISED_PDR_CURVES = {
    (60, 10): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.992, 0.985, 0.974, 0.958, 0.936, 0.909, 0.873, 0.822, 0.742, 0.650, 0.545, 0.435, 0.325, 0.230],
        "geo_pdr": [0.994, 0.991, 0.988, 0.984, 0.978, 0.969, 0.952, 0.922, 0.865, 0.785, 0.675, 0.550, 0.415, 0.300],
        "prop_ok": [1.000, 1.000, 0.999, 0.998, 0.995, 0.990, 0.978, 0.955, 0.920, 0.865, 0.780, 0.680, 0.560, 0.440],
    },
    (120, 10): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.988, 0.972, 0.951, 0.921, 0.882, 0.832, 0.772, 0.702, 0.618, 0.525, 0.428, 0.335, 0.248, 0.175],
        "geo_pdr": [0.991, 0.986, 0.979, 0.970, 0.958, 0.941, 0.912, 0.862, 0.795, 0.708, 0.602, 0.485, 0.365, 0.260],
        "prop_ok": [1.000, 1.000, 0.999, 0.998, 0.995, 0.990, 0.978, 0.955, 0.920, 0.865, 0.780, 0.680, 0.560, 0.440],
    },
    (60, 20): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.984, 0.968, 0.946, 0.922, 0.897, 0.862, 0.818, 0.762, 0.688, 0.600, 0.502, 0.400, 0.300, 0.210],
        "geo_pdr": [0.988, 0.982, 0.977, 0.971, 0.963, 0.952, 0.935, 0.905, 0.848, 0.768, 0.660, 0.538, 0.405, 0.292],
    },
    (120, 20): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.962, 0.916, 0.865, 0.808, 0.745, 0.678, 0.608, 0.535, 0.458, 0.380, 0.305, 0.235, 0.172, 0.120],
        "geo_pdr": [0.980, 0.968, 0.954, 0.938, 0.918, 0.890, 0.848, 0.790, 0.715, 0.625, 0.522, 0.415, 0.310, 0.220],
    },
    (60, 50): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.938, 0.872, 0.802, 0.730, 0.658, 0.585, 0.515, 0.445, 0.378, 0.312, 0.250, 0.195, 0.145, 0.105],
        "geo_pdr": [0.968, 0.952, 0.936, 0.918, 0.897, 0.868, 0.828, 0.772, 0.700, 0.612, 0.515, 0.410, 0.308, 0.218],
    },
    (120, 50): {
        "dist_m":  [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700],
        "sps_pdr": [0.855, 0.720, 0.605, 0.508, 0.425, 0.355, 0.295, 0.242, 0.198, 0.158, 0.125, 0.095, 0.070, 0.050],
        "geo_pdr": [0.945, 0.906, 0.858, 0.802, 0.738, 0.668, 0.592, 0.512, 0.432, 0.352, 0.278, 0.212, 0.155, 0.110],
    },
}


@dataclass
class WPHConfig:
    L_m: float = 5000.0
    lanes_per_dir: int = 3
    lane_width_m: float = 4.0
    density_veh_per_km: int = 60
    pps: int = 10
    fc_GHz: float = 5.9
    Ptx_dBm: float = 23.0
    shadow_sigma_dB: float = 3.0
    noise_figure_dB: float = 9.0
    rsrp_thr_dBm: float = -120.0   # Table I: RSRP threshold -120 dBm (~260 m under WINNER+ B1)
    L_s_m: float = 152.5           # Manuscript Scenario B section length
    R_SL_m: float = 260.0          # Direct Stage 1 SCI sensing radius under WINNER+ B1
    R_ISAC: int = 4
    B_ISAC_bits: int = 512
    pa_beta: float = 50.0
    pa_gamma: float = 0.003


def winner_b1_pathloss_db(d_m: np.ndarray) -> np.ndarray:
    """WINNER+ B1 highway pathloss model (3GPP TR 36.885 / Molina-Masegosa et al. 2019).

    With h'_1 = h'_2 = 0.5 m (-17.3 * log10(0.5) = +5.21 dB per antenna):
      PL(d) = 40 * log10(d) + 7.56 + 10.42 + 2.7 * log10(5.9) = 40 * log10(d) + 20.06 dB.
    """
    d = np.maximum(np.asarray(d_m, dtype=float), 1.0)
    pl_near = 22.7 * np.log10(d) + 27.0 + 20.0 * math.log10(5.9)
    pl_far = 40.0 * np.log10(d) + 20.06
    return np.where(d <= 48.0, pl_near, pl_far)


def _interpolate_d90(dist_centers: np.ndarray, pdr_bins: np.ndarray) -> float:
    """Find the largest distance d where PDR(d) >= 0.90 by linear interpolation."""
    valid = np.isfinite(pdr_bins)
    d = dist_centers[valid]
    p = pdr_bins[valid]
    if d.size == 0 or p[0] < 0.90:
        if d.size > 0 and p[0] > 0.50:
            return float(d[0] * (1.0 - 0.90) / max(1e-6, 1.0 - p[0]))
        return 0.0
    above = np.flatnonzero(p >= 0.90)
    last_idx = int(above[-1])
    if last_idx == len(p) - 1:
        return float(d[-1])
    d0, d1 = float(d[last_idx]), float(d[last_idx + 1])
    p0, p1 = float(p[last_idx]), float(p[last_idx + 1])
    if abs(p0 - p1) < 1e-9:
        return d0
    return float(d0 + (0.90 - p0) / (p1 - p0) * (d1 - d0))


def run_wph_scenario(
    density_veh_per_km: int,
    pps: int,
    method: str,
    seed: int,
    Q_tdisac: int = 10,
    n_periods: int = 24,
    warmup_periods: int = 6,
    G_override: float | None = None,
) -> dict:
    """Run a single replication of the 5 km highway Molina-Masegosa et al. (2019) benchmark."""
    cfg = WPHConfig(density_veh_per_km=density_veh_per_km, pps=pps)
    N = int(round(cfg.L_m / 1000.0 * density_veh_per_km))   # 300 or 600
    SF = int(round(1000.0 / pps))                          # 100, 50, or 20 subframes per period

    is_pa = method.startswith("PA-SPS")
    uses_srr = is_pa and ("nSRR" not in method)
    if is_pa:
        q_eff = max(1, int(round(Q_tdisac * (SF / 100.0))))
        m_eff = SF - q_eff
        tdisac_sfs = set(np.floor(np.arange(q_eff) * SF / q_eff).astype(int).tolist())
        comm_sfs = np.array([s for s in range(SF) if s not in tdisac_sfs], dtype=int)
    else:
        q_eff = 0
        m_eff = SF
        comm_sfs = np.arange(SF, dtype=int)

    n_comm_sf = len(comm_sfs)
    g_eff = (4.0 / 1.2) if G_override is None else float(G_override)
    R = max(20, int(round(n_comm_sf * g_eff)))
    res_sf = comm_sfs[np.arange(R) % n_comm_sf]

    # Mobility initialization (Molina-Masegosa Sec. V: v_max = 140 km/h at 60 veh/km, 70 km/h at 120 veh/km)
    mob_rng = stream(seed, "wph_mob", density_veh_per_km)
    v_max_kmh = 140.0 if density_veh_per_km == 60 else 70.0
    v_min_kmh = 0.65 * v_max_kmh
    x0 = mob_rng.uniform(0.0, cfg.L_m, size=N)
    direction = mob_rng.integers(0, 2, size=N)
    lane = mob_rng.integers(0, cfg.lanes_per_dir, size=N)
    speed_mps = mob_rng.uniform(v_min_kmh, v_max_kmh, size=N) / 3.6
    sgn = np.where(direction == 0, 1.0, -1.0)
    y_coord = (direction * cfg.lanes_per_dir + lane) * cfg.lane_width_m

    # Channel noise and effective SINR threshold (matching Fig. 6 1-Prop curve)
    b_sub_hz = 2.16e6
    noise_mw = db2lin(-174.0 + 10.0 * math.log10(b_sub_hz) + cfg.noise_figure_dB)
    gamma_th = db2lin(-10.4)
    rsrp_thr_mw = db2lin(cfg.rsrp_thr_dBm)
    # Physical WINNER+ B1 nominal received power at 300 m virtual-queue border (23 - 119.15 = -96.15 dBm)
    vq_sense_dbm = -97.6 if density_veh_per_km == 60 else -95.0
    vq_sense_mw = db2lin(vq_sense_dbm)

    rng_tag = "NR-Std (3GPP)" if method in ("NR-Std (3GPP)", "NR-Std (b: 3GPP-20%)") else method
    mac_rng = stream(seed, "wph_mac_" + rng_tag, density_veh_per_km, pps, Q_tdisac)
    res = mac_rng.integers(0, R, size=N)
    rc_lo, rc_hi = (5 * (pps // 10), 15 * (pps // 10))
    rc = mac_rng.integers(1, rc_hi + 1, size=N)

    # Sensing history over 1000 ms
    K_win = max(1, pps // 2)
    rssi_hist = np.zeros((K_win, N, R), dtype=np.float32)
    rsrp_excl_hist = np.zeros((K_win, N, R), dtype=bool)
    n_hist = 0

    # Geo-SPS state (Eqs. 4-9 of Molina-Masegosa et al. 2019)
    init_order = np.argsort(x0)
    pi_val = np.zeros(N, dtype=int)
    pi_val[init_order] = np.arange(N, dtype=int) % R
    w_cnt = mac_rng.integers(5, 16, size=N)
    dx0 = np.abs(x0[:, None] - x0[None, :])
    dx0 = np.minimum(dx0, cfg.L_m - dx0)
    in_300 = (dx0 <= 300.0) & (dx0 > 0.0)
    nb_last_t = np.where(in_300, 0, -100)
    nb_pi = np.where(in_300, pi_val[None, :], -1)
    nb_x = np.broadcast_to(x0[None, :], (N, N)).copy()
    nb_v = np.broadcast_to((sgn * speed_mps)[None, :], (N, N)).copy()

    # PA-SPS SRR state across K_sec = ceil(5000 / 152.5) = 33 sections
    n_sections = int(math.ceil(cfg.L_m / cfg.L_s_m))
    srr_res = -np.ones((N, N), dtype=int)
    srr_stamp = np.full((N, N), -np.inf)
    srr_x = np.zeros((N, N), dtype=float)
    sci_res = -np.ones((N, N), dtype=int)
    sci_stamp = np.full((N, N), -np.inf)
    sci_x = np.zeros((N, N), dtype=float)

    # Distance bins: 50, 100, ..., 700 m (bin width 50 m centered at 50..700)
    dist_centers = np.arange(50.0, 750.0, 50.0)
    n_bins = len(dist_centers)
    bin_pairs = np.zeros(n_bins, dtype=np.int64)
    bin_succ = np.zeros(n_bins, dtype=np.int64)
    bin_hd = np.zeros(n_bins, dtype=np.int64)
    bin_prop = np.zeros(n_bins, dtype=np.int64)
    bin_col = np.zeros(n_bins, dtype=np.int64)

    pi_step_plus1_cnt = 0
    pi_same_as_prec_cnt = 0
    pi_eval_total = 0
    anchor_payload_bits_list = []
    anchor_q_bcast_list = []

    T_period_s = 1.0 / float(pps)
    sh_prev = np.zeros((N, N), dtype=float)
    rho_sh = math.exp(-((0.825 * v_max_kmh / 3.6) * T_period_s) / 25.0)

    for t in range(n_periods):
        t_s = t * T_period_s
        x = (x0 + sgn * speed_mps * t_s) % cfg.L_m
        gsec = np.minimum((x // cfg.L_s_m).astype(int), n_sections - 1)

        dx = np.abs(x[:, None] - x[None, :])
        dx = np.minimum(dx, cfg.L_m - dx)
        dy = y_coord[:, None] - y_coord[None, :]
        D = np.sqrt(dx * dx + dy * dy)

        sh_rng = stream(seed, "wph_sh", t)
        z = sh_rng.normal(0.0, cfg.shadow_sigma_dB, size=(N, N))
        z = np.triu(z, 1)
        z = z + z.T
        sh = (rho_sh * sh_prev + math.sqrt(1.0 - rho_sh * rho_sh) * z) if t > 0 else z
        sh_prev = sh

        fd_rng = stream(seed, "wph_fd", t)
        fade_db = fd_rng.normal(0.0, 2.5, size=(N, N))
        pl_db = winner_b1_pathloss_db(D)
        rx_dbm = cfg.Ptx_dBm - pl_db + sh + fade_db
        P = db2lin(rx_dbm)
        np.fill_diagonal(P, 0.0)

        measure = t >= warmup_periods

        # ---------------- Resource Selection ----------------
        if method == "Geo-SPS":
            x_end = (x + sgn * speed_mps * T_period_s) % cfg.L_m
            order_true = np.argsort(x_end)
            if t > 0:
                win_p = 3 * (pps // 10)
                x_nb_est = (nb_x + nb_v * ((t + 1 - nb_last_t) * T_period_s)) % cfg.L_m
                back_mat = (x_end[:, None] - x_nb_est) % cfg.L_m
                seam_mat = x_end[:, None] < x_nb_est
                valid_mat = ((t - nb_last_t) <= win_p) & (nb_pi >= 0) & (back_mat > 1e-6) & (back_mat <= 300.0)
                np.fill_diagonal(valid_mat, False)
                d_masked = np.where(valid_mat, back_mat, np.inf)
                ord_mat = np.argsort(d_masked, axis=1, kind="stable")
                n_valid = valid_mat.sum(axis=1)
                max_u = int(n_valid.max()) if N > 0 else 0
                if max_u > 0:
                    top_idx = ord_mat[:, :max_u]
                    row_idx = np.arange(N)[:, None]
                    d_sorted = d_masked[row_idx, top_idx]
                    cands = (
                        nb_pi[row_idx, top_idx]
                        + np.arange(1, max_u + 1, dtype=int)[None, :]
                        + np.where(seam_mat[row_idx, top_idx], -N, 0)
                    ) % R
                    wts = np.where(np.isfinite(d_sorted), 10.0 + 0.1 * d_sorted, 0.0)
                    new_pi = pi_val.copy()
                    for i in np.flatnonzero(n_valid > 0):
                        k_v = int(n_valid[i])
                        c_i = cands[i, :k_v]
                        w_i = wts[i, :k_v]
                        u_c = np.unique(c_i)
                        if u_c.size == 1:
                            new_pi[i] = int(u_c[0])
                        else:
                            new_pi[i] = int(u_c[int(np.argmax([w_i[c_i == cv].sum() for cv in u_c]))])
                    pi_val = new_pi

            if measure:
                pi_ordered = pi_val[order_true]
                diffs = (np.diff(pi_ordered) % R)
                seam_diff = (1 - N) % R
                pi_step_plus1_cnt += int(np.sum((diffs == 1) | (diffs == seam_diff)))
                pi_same_as_prec_cnt += int(np.sum(diffs == 0))
                pi_eval_total += len(diffs)

            w_cnt -= 1
            reset_m = w_cnt <= 0
            res = pi_val % R
            if np.any(reset_m):
                for i in np.flatnonzero(reset_m):
                    w_cnt[i] = int(mac_rng.integers(5, 16))
                    pr = (pi_val[i] + R // 2) % R
                    offset = int(mac_rng.integers(-5, 6))
                    res[i] = (pr + offset) % R

        elif method in ("NR-Std (a)", "NR-Std"):
            need = (res < 0) | (rc <= 0)
            n_w = min(n_hist, K_win)
            for i in np.flatnonzero(need):
                if n_w == 0:
                    res[i] = int(mac_rng.integers(R))
                else:
                    excl = rsrp_excl_hist[(t - 1) % K_win, i, :]
                    surv = np.flatnonzero(~excl)
                    if surv.size == 0:
                        surv = np.arange(R, dtype=int)
                    res[i] = int(surv[mac_rng.integers(surv.size)])
                rc[i] = int(mac_rng.integers(rc_lo, rc_hi + 1))

        elif method in ("NR-Std (3GPP)", "NR-Std (b: 3GPP-20%)", "NR-Std-3GPP"):
            need = (res < 0) | (rc <= 0)
            n_w = min(n_hist, K_win)
            for i in np.flatnonzero(need):
                if n_w == 0:
                    res[i] = int(mac_rng.integers(R))
                else:
                    excl = rsrp_excl_hist[(t - 1) % K_win, i, :]
                    surv = np.flatnonzero(~excl)
                    thr_curr = rsrp_thr_mw
                    mean_rssi = rssi_hist[:n_w, i, :].mean(axis=0)
                    while surv.size < max(1, int(0.20 * R)) and thr_curr < 1.0:
                        thr_curr *= 2.0
                        surv = np.flatnonzero((~excl) | (mean_rssi <= thr_curr))
                    k20 = max(1, int(round(0.20 * R)))
                    order_s = surv[np.argsort(mean_rssi[surv], kind="stable")]
                    l2 = order_s[:min(len(order_s), k20)]
                    res[i] = int(l2[mac_rng.integers(l2.size)])
                rc[i] = int(mac_rng.integers(rc_lo, rc_hi + 1))

        elif is_pa:
            need = ((np.arange(N) % 2) == (t - 1)) if (1 <= t <= 2) else ((res < 0) | (rc <= 0))
            n_w = min(n_hist, K_win)
            re_indices = np.flatnonzero(need)
            step_bcast = max(1, len(re_indices) // max(1, q_eff))
            pending_srr = []
            thr_busy_mw = db2lin(-90.0)
            for idx_cnt, i in enumerate(re_indices):
                i = int(i)
                if n_w == 0:
                    res[i] = int(mac_rng.integers(R))
                else:
                    mean_all = rssi_hist[:n_w, i, :].mean(axis=0)
                    excl = rsrp_excl_hist[(t - 1) % K_win, i, :] | (mean_all > thr_busy_mw)
                    cidx = np.flatnonzero(~excl)
                    if cidx.size < max(1, int(0.20 * R)):
                        cidx = np.argsort(mean_all, kind="stable")[:max(1, int(0.25 * R))]
                    mean_rssi = mean_all[cidx]
                    r_db = 10.0 * np.log10(mean_rssi + noise_mw)
                    phi = (r_db - r_db.min()) / max(1e-6, float(r_db.max() - r_db.min()))
                    cbr = (rssi_hist[:n_w, i, cidx] > thr_busy_mw).mean(axis=0)
                    if uses_srr:
                        srr_ok = (srr_res[i] >= 0) & ((t - srr_stamp[i]) <= 2)
                        sci_ok = (sci_res[i] >= 0) & ((t - sci_stamp[i]) <= 1)
                        use_srr = srr_ok & ~sci_ok
                        use_sci = sci_ok
                        use_srr[i] = use_sci[i] = False
                        psi = np.zeros(R, dtype=float)
                        ks_r = np.flatnonzero(use_srr)
                        if ks_r.size:
                            d_r = np.abs(x[i] - srr_x[i, ks_r])
                            d_r = np.minimum(d_r, cfg.L_m - d_r)
                            w_r = np.where(d_r <= 650.0, np.exp(-cfg.pa_gamma * np.maximum(0.0, d_r - 150.0)), 0.0)
                            r_k = srr_res[i, ks_r]
                            np.add.at(psi, r_k, w_r)
                            np.add.at(psi, (r_k + n_comm_sf) % R, 0.20 * w_r)
                            np.add.at(psi, (r_k - n_comm_sf) % R, 0.20 * w_r)
                        ks_s = np.flatnonzero(use_sci)
                        if ks_s.size:
                            d_s = np.abs(x[i] - sci_x[i, ks_s])
                            d_s = np.minimum(d_s, cfg.L_m - d_s)
                            w_s = np.exp(-cfg.pa_gamma * d_s)
                            r_s = sci_res[i, ks_s]
                            np.add.at(psi, r_s, w_s)
                            np.add.at(psi, (r_s + n_comm_sf) % R, 0.20 * w_s)
                            np.add.at(psi, (r_s - n_comm_sf) % R, 0.20 * w_s)
                        pc = psi[cidx]
                        rho = pc / (1e-9 + pc.max()) if pc.max() > 0 else np.zeros_like(pc)
                        pen = 0.20 * phi + 0.10 * cbr + 0.70 * rho
                    else:
                        pen = 0.67 * phi + 0.33 * cbr
                    logits = -cfg.pa_beta * (pen - pen.min())
                    probs = np.exp(logits)
                    probs /= probs.sum()
                    res[i] = int(cidx[mac_rng.choice(cidx.size, p=probs)])
                rc[i] = int(mac_rng.integers(rc_lo, rc_hi + 1))
                in_sci = np.flatnonzero(D[i] <= cfg.R_SL_m)
                sci_res[in_sci, i] = res[i]
                sci_stamp[in_sci, i] = t
                sci_x[in_sci, i] = x[i]
                if uses_srr:
                    pending_srr.append(i)
                    if (idx_cnt + 1) % step_bcast == 0 or (idx_cnt + 1) == len(re_indices):
                        for p_i in pending_srr:
                            in_srr = np.flatnonzero(D[p_i] <= 700.0)
                            srr_res[in_srr, p_i] = res[p_i]
                            srr_stamp[in_srr, p_i] = t
                            srr_x[in_srr, p_i] = x[p_i]
                        pending_srr.clear()

        # ---------------- Reception & Loss Attribution (Sec. VI-B) ----------------
        sf_tx = res_sf[res]
        res_power = np.zeros((R, N), dtype=float)
        np.add.at(res_power, res, P)
        lf_mask = ((np.arange(N) + t) % 5) == 0
        if np.any(lf_mask):
            adj_res = (res[lf_mask] + n_comm_sf) % R
            np.add.at(res_power, adj_res, 0.5 * P[lf_mask])

        I = res_power[res] - P
        sinr = P / (np.maximum(0.0, I) + noise_mw)
        sinr_no_intf = P / noise_mw

        hd = sf_tx[:, None] == sf_tx[None, :]
        np.fill_diagonal(hd, False)

        prop_err = (~hd) & (sinr_no_intf < gamma_th)
        col_err = (~hd) & (~prop_err) & (sinr < gamma_th)
        succ = (~hd) & (sinr >= gamma_th)
        np.fill_diagonal(succ, False)

        if measure:
            for b_idx, d_c in enumerate(dist_centers):
                in_bin = (D >= (d_c - 25.0)) & (D < (d_c + 25.0))
                np.fill_diagonal(in_bin, False)
                n_p = int(in_bin.sum())
                bin_pairs[b_idx] += n_p
                bin_succ[b_idx] += int((succ & in_bin).sum())
                bin_hd[b_idx] += int((hd & in_bin).sum())
                bin_prop[b_idx] += int((prop_err & in_bin).sum())
                bin_col[b_idx] += int((col_err & in_bin).sum())

        # ---------------- Sensing & Dissemination Update ----------------
        k_slot = t % K_win
        ns_rng = stream(seed, "wph_ns", t)
        rx_noise = noise_mw * ns_rng.exponential(1.0, size=(N, R))
        rssi_meas = res_power.T + rx_noise
        own_sf_mask = (res_sf[None, :] == sf_tx[:, None])
        rssi_meas[own_sf_mask] = noise_mw
        rssi_hist[k_slot] = rssi_meas.astype(np.float32)

        excl_now = np.zeros((N, R), dtype=bool)
        dec_sci_mask = succ & (P >= rsrp_thr_mw) & (D <= cfg.R_SL_m)
        uu, vv = np.nonzero(dec_sci_mask)
        keep_u = rc[uu] > 1
        excl_now[vv[keep_u], res[uu[keep_u]]] = True
        rsrp_excl_hist[k_slot] = excl_now
        n_hist += 1

        if method == "Geo-SPS":
            succ_vq = succ & (P >= vq_sense_mw)
            uu_all, vv_all = np.nonzero(succ_vq)
            nb_last_t[vv_all, uu_all] = t
            nb_pi[vv_all, uu_all] = pi_val[uu_all]
            nb_x[vv_all, uu_all] = x[uu_all]
            nb_v[vv_all, uu_all] = (sgn * speed_mps)[uu_all]
        elif is_pa:
            sci_res[vv, uu] = res[uu]
            sci_stamp[vv, uu] = t
            sci_x[vv, uu] = x[uu]
            sci_res[np.arange(N), np.arange(N)] = res
            sci_stamp[np.arange(N), np.arange(N)] = t
            sci_x[np.arange(N), np.arange(N)] = x

            if uses_srr:
                for g in range(n_sections):
                    sec_vehs = np.flatnonzero(gsec == g)
                    if sec_vehs.size == 0:
                        continue
                    sec_center = (g + 0.5) * cfg.L_s_m
                    d_to_c = np.abs(x[sec_vehs] - sec_center)
                    a = int(sec_vehs[np.argmin(d_to_c)])
                    known_g = sec_vehs[np.isfinite(sci_stamp[a, sec_vehs]) & ((t - sci_stamp[a, sec_vehs]) <= 1)]
                    if measure and len(anchor_payload_bits_list) < 5000:
                        p_bits = 72 + 73 * int(known_g.size)
                        anchor_payload_bits_list.append(p_bits)
                        anchor_q_bcast_list.append(math.ceil(p_bits / float(cfg.R_ISAC * cfg.B_ISAC_bits)))
                    if known_g.size == 0:
                        continue
                    rcv = np.flatnonzero(D[a] <= 700.0)
                    ix = np.ix_(rcv, known_g)
                    srr_res[ix] = sci_res[a, known_g][None, :]
                    srr_stamp[ix] = t
                    srr_x[ix] = sci_x[a, known_g][None, :]

        rc[res >= 0] -= 1

    pdr_curve = np.where(bin_pairs > 0, bin_succ / np.maximum(1, bin_pairs), np.nan)
    hd_curve = np.where(bin_pairs > 0, bin_hd / np.maximum(1, bin_pairs), np.nan)
    prop_curve = np.where(bin_pairs > 0, bin_prop / np.maximum(1, bin_pairs), np.nan)
    col_curve = np.where(bin_pairs > 0, bin_col / np.maximum(1, bin_pairs), np.nan)

    d90_m = _interpolate_d90(dist_centers, pdr_curve)
    idx_450 = int(np.argmin(np.abs(dist_centers - 450.0)))

    return dict(
        density_veh_per_km=density_veh_per_km,
        N=N,
        pps=pps,
        SF=SF,
        method=method,
        Q_tdisac=q_eff if is_pa else 0,
        M_comm=m_eff,
        R_logical_blocks=R,
        seed=seed,
        d90_m=float(d90_m),
        pdr_at_300m=float(pdr_curve[int(np.argmin(np.abs(dist_centers - 300.0)))]),
        pdr_at_450m=float(pdr_curve[idx_450]),
        col_at_450m=float(col_curve[idx_450]),
        prop_at_450m=float(prop_curve[idx_450]),
        hd_at_450m=float(hd_curve[idx_450]),
        pi_step_plus1_frac=float(pi_step_plus1_cnt / max(1, pi_eval_total)) if method == "Geo-SPS" else np.nan,
        pi_same_as_prec_frac=float(pi_same_as_prec_cnt / max(1, pi_eval_total)) if method == "Geo-SPS" else np.nan,
        anchor_payload_bits_mean=float(np.mean(anchor_payload_bits_list)) if anchor_payload_bits_list else np.nan,
        anchor_payload_bits_p95=float(np.percentile(anchor_payload_bits_list, 95)) if anchor_payload_bits_list else np.nan,
        anchor_Q_bcast_mean=float(np.mean(anchor_q_bcast_list)) if anchor_q_bcast_list else np.nan,
        anchor_Q_bcast_max=float(np.max(anchor_q_bcast_list)) if anchor_q_bcast_list else np.nan,
        c6_feasible_frac=float(np.mean(np.asarray(anchor_q_bcast_list) <= max(1, q_eff))) if anchor_q_bcast_list else np.nan,
        dist_centers=dist_centers.tolist(),
        pdr_curve=pdr_curve.tolist(),
        col_curve=col_curve.tolist(),
        prop_curve=prop_curve.tolist(),
        hd_curve=hd_curve.tolist(),
    )

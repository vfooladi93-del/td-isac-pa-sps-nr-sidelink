# Paper mapping: Geo-SPS position-indexed baseline (Molina-Masegosa et al., IEEE TVT 2019).
"""Geo-SPS NR-V2X Mode 2 adaptation (Molina-Masegosa et al., IEEE TVT 2019, WP-E1 / Gate 4 G4-5 / Gate 5 G5-9 / Gate 6 G6-2)."""
from __future__ import annotations

import math
import numpy as np


MU_VOTE = 10.0
ETA_VOTE = 0.1
M_WIN = 5
W_MIN = 5
W_MAX = 15


def pi_to_slot_block(pi: int, sf_count: int, n_pos: int) -> tuple[int, int]:
    """Bijective mapping from PosIndex in {0..sf_count*n_pos-1} to (sf_idx, block_idx)."""
    if sf_count <= 0 or n_pos <= 0:
        raise ValueError("sf_count and n_pos must be positive")
    N_pool = sf_count * n_pos
    pi_mod = int(pi) % N_pool
    sf_idx = pi_mod % sf_count
    R = (pi_mod // sf_count) % n_pos
    if n_pos % 2 == 1:
        block_idx = (2 * R) % n_pos
    else:
        block_idx = (2 * R) % n_pos + (2 * R) // n_pos
    return int(sf_idx), int(block_idx)


def slot_block_to_pi(sf_idx: int, block_idx: int, sf_count: int, n_pos: int) -> int:
    """Inverse of pi_to_slot_block (used for bijectivity verification)."""
    if n_pos % 2 == 1:
        inv2 = (n_pos + 1) // 2
        R = (int(block_idx) * inv2) % n_pos
    else:
        if block_idx % 2 == 0:
            R = int(block_idx) // 2
        else:
            R = (n_pos // 2) + (int(block_idx) - 1) // 2
    return int(R * sf_count + (int(sf_idx) % sf_count))


def random_window_center(pi: int, N_pool: int, sf_count: int) -> int:
    """Eq. (9) / WP-E1 center of random transmission window PR."""
    return int((int(pi) + (N_pool // 2) - (sf_count // 2)) % N_pool)


def vote_pos_index(
    prev_pi: int,
    preceding_pis: np.ndarray,
    preceding_dists_m: np.ndarray,
    N_pool: int,
    mu: float = MU_VOTE,
    eta: float = ETA_VOTE,
    seam_offsets: np.ndarray | None = None,
) -> int:
    """Eq. (4) distance-weighted PosIndex voting from ordered preceding vehicles u=1..U."""
    U = len(preceding_pis)
    if U == 0 or N_pool <= 0:
        return int(prev_pi) % max(N_pool, 1)
    u_ranks = np.arange(1, U + 1, dtype=int)
    if seam_offsets is not None:
        cands = (np.asarray(preceding_pis, dtype=int) + u_ranks + np.asarray(seam_offsets, dtype=int)) % N_pool
    else:
        cands = (np.asarray(preceding_pis, dtype=int) + u_ranks) % N_pool
    c0 = int(cands[0])
    if U == 1 or bool(np.all(cands == c0)):
        return c0
    wts = float(mu) + float(eta) * np.asarray(preceding_dists_m, dtype=float)
    scores = {}
    for idx in range(U):
        c_val = int(cands[idx])
        scores[c_val] = scores.get(c_val, 0.0) + float(wts[idx])
    best_pi = min(
        scores.keys(),
        key=lambda k: (-round(scores[k], 9), abs(k - prev_pi), k),
    )
    return int(best_pi)


def _longitudinal_coord(
    road,
    xy: np.ndarray,
    posindex_mode: str = "unfolded_perimeter",
    vel: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 1D longitudinal ordering coordinate along the road (supporting G4-5/G6-2 Scenario A-C)."""
    xy = np.atleast_2d(xy)
    if hasattr(road, "L"):
        return xy[:, 0] % road.L
    half = road.half
    L_arm = 2.0 * half
    if posindex_mode == "1d_x_projection":
        return (xy[:, 0] + half) % L_arm
    if posindex_mode == "polar_atan2":
        ang = np.arctan2(xy[:, 1], xy[:, 0]) + math.pi
        return (ang / (2.0 * math.pi)) * (2.0 * L_arm)
    # Default unfolded_perimeter: unfold E-W and N-S arms into [0, 2*L_arm) with per-arm modulo wrap
    if vel is not None:
        vel_arr = np.atleast_2d(vel)
        has_vel = (np.abs(vel_arr[:, 0]) + np.abs(vel_arr[:, 1])) > 1e-6
        on_ew = np.where(has_vel, np.abs(vel_arr[:, 0]) >= np.abs(vel_arr[:, 1]), np.abs(xy[:, 1]) <= np.abs(xy[:, 0]))
    else:
        on_ew = np.abs(xy[:, 1]) <= np.abs(xy[:, 0])
    ew_c = (xy[:, 0] + half) % L_arm
    ns_c = L_arm + ((xy[:, 1] + half) % L_arm)
    return np.where(on_ew, ew_c, ns_c)


def _road_perimeter(road, posindex_mode: str = "unfolded_perimeter") -> float:
    if hasattr(road, "L"):
        return float(road.L)
    if posindex_mode == "1d_x_projection":
        return float(2.0 * road.half)
    return float(4.0 * road.half)


def ensure_state(sim):
    """Initialize per-vehicle Geo-SPS local state on the simulation instance."""
    if hasattr(sim, "_geosps_init") and sim._geosps_init:
        return
    allowed_slots = np.unique(sim.res_slot[sim.sps_pool])
    allowed_grps = np.unique(sim.res_grp[sim.sps_pool])
    sim._geo_slots = allowed_slots
    sim._geo_grps = allowed_grps
    sim._geo_sf = int(allowed_slots.size)
    sim._geo_npos = int(allowed_grps.size)
    sim._geo_Npool = max(1, sim._geo_sf * sim._geo_npos)
    grid = np.full((sim._geo_sf, sim._geo_npos), -1, dtype=int)
    slot_map = {int(s): idx for idx, s in enumerate(allowed_slots)}
    grp_map = {int(g): idx for idx, g in enumerate(allowed_grps)}
    for r in np.flatnonzero(sim.sps_pool):
        s_i = slot_map.get(int(sim.res_slot[r]), -1)
        g_i = grp_map.get(int(sim.res_grp[r]), -1)
        if s_i >= 0 and g_i >= 0:
            grid[s_i, g_i] = int(r)
    sim._geo_grid = grid
    st0 = sim.road.state(sim.veh, 0.0)
    g0 = sim.cfg.get("geosps", {})
    pos_mode0 = str(g0.get("posindex_mode", g0.get("scenA_pos_index_mode", "unfolded_perimeter")))
    gps_sig = float(g0.get("gps_noise_std_m", 0.0))
    xy0 = st0["xy"].copy()
    if gps_sig > 0.0:
        xy0 = xy0 + sim.mac_rng.normal(0.0, gps_sig, size=xy0.shape)
    c0 = _longitudinal_coord(sim.road, xy0, pos_mode0, st0.get("vel"))
    init_ord = np.argsort(c0, kind="mergesort")
    sim.geo_pi = np.zeros(sim.N, dtype=int)
    sim.geo_pi[init_ord] = np.arange(sim.N, dtype=int) % sim._geo_Npool
    sim.geo_rx_pi = np.full((sim.N, sim.N), -1, dtype=int)
    # Warm-initialize local neighbor table at t=0 for vehicles within sensing range
    D0 = sim.road.pairwise_distance(st0["xy"])
    in_r0 = (D0 <= max(sim.Rsl, 350.0)) & (D0 > 0.0)
    ii0, jj0 = np.nonzero(in_r0)
    sim.sci.t[ii0, jj0] = 0.0
    sim.sci.xy[ii0, jj0] = xy0[jj0]
    sim.sci.vel[ii0, jj0] = st0["vel"][jj0]
    sim.geo_rx_pi[ii0, jj0] = sim.geo_pi[jj0]
    sim.geo_rx_pi[np.arange(sim.N), np.arange(sim.N)] = sim.geo_pi
    sim.geo_w_target = sim.mac_rng.integers(W_MIN, W_MAX + 1, size=sim.N)
    sim.geo_tx_count = np.zeros(sim.N, dtype=int)
    sim.geo_overhead_bits = int(math.ceil(math.log2(max(2, sim._geo_Npool))))
    sim._geosps_init = True


def update_decoded_pis(sim, succ_sense: np.ndarray, tx: np.ndarray):
    """Update locally decoded PosIndex cache from beacons received in this superframe."""
    ensure_state(sim)
    txi = np.flatnonzero(tx)
    if txi.size == 0:
        return
    dec_mat = succ_sense[txi].copy()
    dec_mat[np.arange(txi.size), txi] = True
    cc, rr = np.nonzero(dec_mat)
    if rr.size:
        U_cols = txi[cc]
        sim.geo_rx_pi[rr, U_cols] = sim.geo_pi[U_cols]


def evaluate_posindex_Metrics(sim, t0: float, st: dict) -> tuple[int, int, int]:
    """Compute (correct_plus1_cnt, same_posindex_col_cnt, total_adj_pairs) at end of superframe t0."""
    ensure_state(sim)
    if sim.N <= 1:
        return 0, 0, 0
    g_cfg = sim.cfg.get("geosps", {})
    pos_mode = str(g_cfg.get("posindex_mode", g_cfg.get("scenA_pos_index_mode", "unfolded_perimeter")))
    dt_end_s = float(sim.Tsf) / 1000.0
    xy_end = st["xy"] + st["vel"] * dt_end_s
    c_end = _longitudinal_coord(sim.road, xy_end, pos_mode, st.get("vel"))
    ord_idx = np.argsort(c_end, kind="mergesort")
    pi_ord = sim.geo_pi[ord_idx]
    diffs = np.diff(pi_ord) % sim._geo_Npool
    seam_diff = (1 - sim.N) % sim._geo_Npool
    n_plus1 = int(np.sum((diffs == 1) | (diffs == seam_diff)))
    n_same = int(np.sum(diffs == 0))
    return n_plus1, n_same, int(diffs.size)


def select(sim, i: int, t0: float, st: dict) -> int:
    """Geo-SPS local resource selection for vehicle i at superframe boundary t0."""
    ensure_state(sim)
    N_pool = sim._geo_Npool
    sf_count = sim._geo_sf
    n_pos = sim._geo_npos
    if N_pool <= 0 or sf_count <= 0 or n_pos <= 0:
        return -1

    geo_cfg = sim.cfg.get("geosps", {})
    mu_val = float(geo_cfg.get("mu", geo_cfg.get("mu_weight", MU_VOTE)))
    eta_val = float(geo_cfg.get("eta", geo_cfg.get("eta_weight", ETA_VOTE)))
    m_win = int(geo_cfg.get("M_win", geo_cfg.get("M_win_slots", int(sim.cfg['mac'].get('geo_M', 5)))))
    pos_mode = str(geo_cfg.get("posindex_mode", geo_cfg.get("scenA_pos_index_mode", "unfolded_perimeter")))
    static_init = bool(geo_cfg.get("static_init_order", False))
    gps_sig = float(geo_cfg.get("gps_noise_std_m", 0.0))
    jit_slots = int(geo_cfg.get("arrival_jitter_slots", 0))

    if t0 > 0.0 and not static_init:
        sci_ti = sim.sci.t[i]
        win_ms = max(float(sim.K), 20.0) * float(sim.Tsf)
        heard = np.isfinite(sci_ti) & ((t0 - sci_ti) <= win_ms) & (sim.geo_rx_pi[i] >= 0)
        heard[i] = False
        nb = np.flatnonzero(heard)

        if nb.size > 0:
            has_L = hasattr(sim.road, "L")
            if has_L and gps_sig == 0.0:
                L_perim = float(sim.road.L)
                dt_end_s = float(sim.Tsf) / 1000.0
                c_own = float((st["xy"][i, 0] + st["vel"][i, 0] * dt_end_s) % L_perim)
                t0_nb = np.floor(sci_ti[nb] / sim.Tsf) * sim.Tsf
                dt_nb_s = np.maximum(0.0, (t0 + sim.Tsf - t0_nb) / 1000.0)
                c_nb = (sim.sci.xy[i, nb, 0] + sim.sci.vel[i, nb, 0] * dt_nb_s) % L_perim
            else:
                own_xy = st["xy"][i]
                if gps_sig > 0.0:
                    own_xy = own_xy + sim.mac_rng.normal(0.0, gps_sig, size=own_xy.shape)
                own_vel = st["vel"][i]
                dt_end_s = float(sim.Tsf) / 1000.0
                own_proj = own_xy + own_vel * dt_end_s
                if pos_mode == "per_arm_independent" and not has_L:
                    own_ew = abs(own_vel[0]) >= abs(own_vel[1]) if (abs(own_vel[0]) + abs(own_vel[1])) > 1e-6 else (abs(own_xy[1]) <= abs(own_xy[0]))
                    nb_vel_now = sim.sci.vel[i, nb]
                    nb_xy_now = sim.sci.xy[i, nb]
                    has_v = (np.abs(nb_vel_now[:, 0]) + np.abs(nb_vel_now[:, 1])) > 1e-6
                    nb_ew = np.where(has_v, np.abs(nb_vel_now[:, 0]) >= np.abs(nb_vel_now[:, 1]), np.abs(nb_xy_now[:, 1]) <= np.abs(nb_xy_now[:, 0]))
                    nb = nb[nb_ew == own_ew]
                if nb.size > 0:
                    t0_nb = np.floor(sci_ti[nb] / sim.Tsf) * sim.Tsf
                    dt_nb_s = np.maximum(0.0, (t0 + sim.Tsf - t0_nb) / 1000.0)
                    nb_proj = sim.sci.xy[i, nb] + sim.sci.vel[i, nb] * dt_nb_s[:, None]
                    if gps_sig > 0.0:
                        nb_proj = nb_proj + sim.mac_rng.normal(0.0, gps_sig, size=nb_proj.shape)
                    c_own = float(_longitudinal_coord(sim.road, own_proj[None, :], pos_mode, own_vel[None, :])[0])
                    c_nb = _longitudinal_coord(sim.road, nb_proj, pos_mode, sim.sci.vel[i, nb])
                    L_perim = _road_perimeter(sim.road, pos_mode)

            if nb.size > 0:
                delta_lon = (c_own - c_nb) % L_perim
                seam_wrapped = c_own < c_nb
                max_q_dist = min(max(sim.Rsl, 350.0), 0.48 * L_perim)
                prec_mask = (delta_lon > 1e-6) & (delta_lon <= max_q_dist)
                if np.any(prec_mask):
                    prec_nb = nb[prec_mask]
                    prec_dists = delta_lon[prec_mask]
                    prec_seam = seam_wrapped[prec_mask]
                    order = np.argsort(prec_dists, kind="mergesort")
                    ordered_nb = prec_nb[order]
                    ordered_dists = prec_dists[order]
                    ordered_seam = prec_seam[order]
                    ordered_pis = sim.geo_rx_pi[i, ordered_nb]
                    seam_off = np.where(ordered_seam, -sim.N, 0) if sim.N < N_pool else None
                    new_pi = vote_pos_index(
                        int(sim.geo_pi[i]), ordered_pis, ordered_dists, N_pool,
                        mu=mu_val, eta=eta_val, seam_offsets=seam_off,
                    )
                    sim.geo_pi[i] = new_pi

    sim.geo_tx_count[i] += 1
    if sim.geo_tx_count[i] >= sim.geo_w_target[i]:
        sim.geo_tx_count[i] = 0
        sim.geo_w_target[i] = int(sim.mac_rng.integers(W_MIN, W_MAX + 1))
        pr = random_window_center(int(sim.geo_pi[i]), N_pool, sf_count)
        offset = int(sim.mac_rng.integers(-m_win, m_win + 1))
        tx_pi = (pr + offset) % N_pool
    else:
        tx_pi = int(sim.geo_pi[i]) % N_pool

    sf_idx, block_idx = pi_to_slot_block(tx_pi, sf_count, n_pos)
    if jit_slots > 0:
        sf_idx = (sf_idx + int(sim.mac_rng.integers(-jit_slots, jit_slots + 1))) % sf_count
    r = int(sim._geo_grid[sf_idx, block_idx])
    if r < 0:
        valid = np.flatnonzero(sim.sps_pool)
        r = int(valid[tx_pi % valid.size]) if valid.size else -1
    return r

# Paper mapping: PA-SPS unified penalty, PHY proxy, SRR update/penalty, and softmax selection (Sec. IV-B/C, Eqs. 19-23).
"""PA-SPS resource selector (Sec. V-A, Algorithm 1 Stages 1-4b) and Stage 1 Gate 1/2/3/4 variants."""
from __future__ import annotations

import numpy as np

from .channel import qfunc
from .common import db2lin

DIAGNOSTIC_ORACLE_SRR_READS_GROUND_TRUTH = True


def phi_proxy(sim, i, own_xy, cidx, t0):
    """Eq. (71): log-normal-inspired PHY-risk score per candidate resource."""
    ch, pa = sim.ch, sim.cfg["pasps"]
    sci_ti = sim.sci.t[i]
    known = np.isfinite(sci_ti) & (t0 - sci_ti <= sim.Tsf)
    known[i] = False
    nb = np.flatnonzero(known)
    if nb.size:
        d = sim.road.dist_to(own_xy, sim.sci.xy[i, nb])
        mask = d <= sim.Rsl
        nb = nb[mask]
        d = d[mask]
    if nb.size == 0 or cidx.size == 0:
        return np.zeros(cidx.size)                       # phi := 0 when N_i is empty

    pbar_db = ch.nominal_rx_dbm(d) - sim.cfg["phy"]["Gamma_th_dB"]
    inv_sig = 1.0 / sim.cfg["phy"]["shadow_sigma_dB"]
    z0 = (pbar_db - ch.noise_dbm) * inv_sig
    base_val = float(qfunc(z0).mean())

    scope = pa.get("sensing_scope", "printed")
    phi_mode = pa.get("phi_mode", "window_mean")
    if scope == "energy_all":
        mrssi = sim.local_mean_rssi_all(i, cidx)
    elif phi_mode == "printed":
        mrssi = sim.local_busy_rssi(i, cidx)
    else:
        mrssi = sim.local_mean_rssi(i, cidx)

    out = np.full(cidx.size, base_val, dtype=float)
    nz = np.flatnonzero(mrssi > 0.0)
    if nz.size:
        ihat_db = 10.0 * np.log10(mrssi[nz] + ch.noise_mw)
        z = (pbar_db[None, :] - ihat_db[:, None]) * inv_sig
        out[nz] = qfunc(z).mean(1)
    return out


def cbr_score(sim, i, cidx):
    """Per-candidate channel busy ratio under printed, lower-threshold, energy-scope (C1), or drop mode."""
    pa = sim.cfg["pasps"]
    mode = pa.get("cbr_mode", "printed")
    if mode == "drop" or cidx.size == 0:
        return np.zeros(cidx.size)
    scope = pa.get("sensing_scope", "printed")
    if mode == "lower_thr":
        delta = float(pa.get("cbr_delta_db", 0.0))
        thr = sim.thr_busy * db2lin(-delta)
        if scope == "energy_all":
            return sim.local_cbr_all_threshold(i, thr, cidx)
        return sim.local_cbr_threshold(i, thr, cidx)
    if scope == "energy_all":
        return sim.local_cbr_all(i, cidx)
    return sim.local_cbr(i, cidx)


def _normalize_rho(pc, pa):
    mode = pa.get("rho_mode", "sum")
    eps = pa["eps_rho"]
    if pc.size == 0:
        return np.zeros(0)
    if mode == "exp":
        return 1.0 - np.exp(-pc)
    if mode == "max":
        m = float(pc.max())
        return pc / (eps + m) if m > 0.0 else np.zeros_like(pc)
    return pc / (eps + float(pc.sum()))


def srr_rho(sim, i, own_xy, cidx, t0, use_stale, own_cxy=None):
    pa = sim.cfg["pasps"]
    Tsps = sim.cfg["mac"]["T_SPS_sf"]
    c_i = own_cxy if own_cxy is not None else sim.road.cell_centroid_of(own_xy[None, :])[0]

    # Diagnostic-only ORACLE-SRR upper bound (G4-1): knows exact active reservations in (R_SL, 2 R_SL]
    if pa.get("oracle_srr_2rsl", False) or sim.method == "PA-SPS-OracleSRR":
        gt = sim.gt
        D_row = gt["D"][i]
        res_snap = getattr(sim, "_res_at_step_start", sim.res)
        trem_snap = getattr(sim, "_trem_at_step_start", sim.trem)
        active = (res_snap >= 0) & (D_row > sim.Rsl) & (D_row <= 2.0 * sim.Rsl)
        active[i] = False
        ks = np.flatnonzero(active)
        psi = np.zeros(sim.R)
        n_used = 0
        if ks.size > 0:
            res_fg = res_snap[ks]
            trem_fg = np.maximum(1.0, trem_snap[ks].astype(float))
            c_k = gt["st"]["cxy"][ks] if "cxy" in gt["st"] else sim.road.cell_centroid_of(gt["st"]["xy"][ks])
            kappa = np.clip(trem_fg, 0.0, Tsps) / Tsps
            dseg = sim.road.dist_to(c_i, c_k)
            w = kappa * np.exp(-pa["gamma_per_m"] * dseg)
            np.add.at(psi, res_fg, w)
            n_used += int(ks.size)
        if getattr(sim, "M_bg", 0) > 0 and hasattr(sim, "_D_bg_to_fg"):
            d_bg = sim._D_bg_to_fg[sim.bg_owner, i]
            bg_act = (sim.bg_res >= 0) & (d_bg > sim.Rsl) & (d_bg <= 2.0 * sim.Rsl)
            b_ks = np.flatnonzero(bg_act)
            if b_ks.size > 0:
                res_bg = sim.bg_res[b_ks]
                trem_bg = np.maximum(1.0, sim.bg_trem[b_ks].astype(float))
                c_bg = sim._st_bg["cxy"][sim.bg_owner[b_ks]]
                kappa_bg = np.clip(trem_bg, 0.0, Tsps) / Tsps
                dseg_bg = sim.road.dist_to(c_i, c_bg)
                w_bg = kappa_bg * np.exp(-pa["gamma_per_m"] * dseg_bg)
                np.add.at(psi, res_bg, w_bg)
                n_used += int(b_ks.size)
        return _normalize_rho(psi[cidx], pa), n_used

    lim = pa["T_stale_sf"] * sim.Tsf
    nmiss_lim = pa["N_miss"] * sim.Tsf
    per_sec_fb = pa.get("fallback_scope", "own_section") == "per_section"

    reg, sci = sim.srr, sim.sci
    reg_ok = (reg.res[i] >= 0) & np.isfinite(reg.stamp[i])
    if not use_stale:
        reg_ok &= (t0 - reg.stamp[i]) <= lim
        if per_sec_fb:
            g_rec = reg.gsec[i]
            sec_ok = (g_rec < 0) | ((t0 - sim.last_report[i, np.maximum(0, g_rec)]) < nmiss_lim)
            reg_ok &= sec_ok
    sci_ok = (sci.res[i] >= 0) & np.isfinite(sci.t[i]) & ((t0 - sci.t[i]) <= lim)
    srr_2hop = bool(pa.get("srr_2hop_only", True))
    inc_bg = bool(pa.get("include_bg_in_srr", True)) and getattr(sim, "M_bg", 0) > 0 and getattr(sim, "bg_srr", None) is not None
    kin_ext = bool(pa.get("kinematic_extrapolation", False))
    if srr_2hop and not inc_bg and not kin_ext:
        take_reg = reg_ok & ~sci_ok
        take_reg[i] = False
        ks_r = np.flatnonzero(take_reg)
        if ks_r.size == 0:
            return np.zeros(cidx.size), 0
        res = reg.res[i, ks_r]
        src = reg.src[i, ks_r]
        trem = reg.trem[i, ks_r]
        c_k = reg.cxy[i, ks_r]
        pos_noise_std = float(pa.get("srr_pos_noise_std_m", 0.0))
        if pos_noise_std > 0.0:
            c_k = c_k + sim.mac_rng.normal(0.0, pos_noise_std, size=c_k.shape)
        if use_stale:
            age_sf = (t0 - src) / sim.Tsf
            rem_eff = np.where(age_sf <= pa["T_stale_sf"], trem - age_sf, np.maximum(1.0, trem))
            kappa = np.clip(rem_eff, 0.0, Tsps) / Tsps
        else:
            elapsed_sfs = np.floor(t0 / sim.Tsf) - np.floor(src / sim.Tsf)
            rem_now = trem - elapsed_sfs
            kappa = np.where(rem_now >= 1.0, np.clip(rem_now, 0.0, Tsps) / Tsps, 0.0)
        dseg = sim.road.dist_to(c_i, c_k)
        w = kappa * np.exp(-pa["gamma_per_m"] * dseg)
        psi = np.zeros(sim.R)
        np.add.at(psi, res, w)
        return _normalize_rho(psi[cidx], pa), int(res.size)

    take_reg = (reg_ok & ~sci_ok) if srr_2hop else (reg_ok & (~sci_ok | (reg.src[i] > sci.t[i])))
    take_sci = np.zeros_like(sci_ok) if srr_2hop else (sci_ok & ~take_reg)
    take_reg[i] = take_sci[i] = False
    ks_r, ks_s = np.flatnonzero(take_reg), np.flatnonzero(take_sci)

    res_parts = []
    src_parts = []
    trem_parts = []
    c_k_parts = []
    xy_parts = []
    vel_parts = []

    if ks_r.size > 0 or ks_s.size > 0:
        res_fg = np.concatenate([reg.res[i, ks_r], sci.res[i, ks_s]])
        src_fg = np.concatenate([reg.src[i, ks_r], sci.t[i, ks_s]])
        trem_fg = np.concatenate([reg.trem[i, ks_r], sci.trem[i, ks_s]])
        res_parts.append(res_fg)
        src_parts.append(src_fg)
        trem_parts.append(trem_fg)
        if pa.get("kinematic_extrapolation", False):
            xy_parts.append(np.concatenate([reg.xy[i, ks_r], sci.xy[i, ks_s]]))
            vel_parts.append(np.concatenate([reg.vel[i, ks_r], sci.vel[i, ks_s]]))
        else:
            c_k_parts.append(np.concatenate([reg.cxy[i, ks_r], sci.cxy[i, ks_s]]))

    # Include physically overheard background streams (when bg_load_frac > 0)
    if pa.get("include_bg_in_srr", True) and getattr(sim, "M_bg", 0) > 0 and getattr(sim, "bg_srr", None) is not None:
        bg_reg, bg_sci = sim.bg_srr, sim.bg_sci
        bg_reg_ok = (bg_reg.res[i] >= 0) & np.isfinite(bg_reg.stamp[i])
        if not use_stale:
            bg_reg_ok &= (t0 - bg_reg.stamp[i]) <= lim
            if per_sec_fb:
                bg_g = bg_reg.gsec[i]
                bg_sec_ok = (bg_g < 0) | ((t0 - sim.last_report[i, np.maximum(0, bg_g)]) < nmiss_lim)
                bg_reg_ok &= bg_sec_ok
        bg_sci_ok = (bg_sci.res[i] >= 0) & np.isfinite(bg_sci.t[i]) & ((t0 - bg_sci.t[i]) <= lim)
        bg_take_reg = (bg_reg_ok & ~bg_sci_ok) if pa.get("srr_2hop_only", True) else (bg_reg_ok & (~bg_sci_ok | (bg_reg.src[i] > bg_sci.t[i])))
        bg_take_sci = np.zeros_like(bg_sci_ok) if pa.get("srr_2hop_only", True) else (bg_sci_ok & ~bg_take_reg)
        b_r, b_s = np.flatnonzero(bg_take_reg), np.flatnonzero(bg_take_sci)
        if b_r.size > 0 or b_s.size > 0:
            res_parts.append(np.concatenate([bg_reg.res[i, b_r], bg_sci.res[i, b_s]]))
            src_parts.append(np.concatenate([bg_reg.src[i, b_r], bg_sci.t[i, b_s]]))
            trem_parts.append(np.concatenate([bg_reg.trem[i, b_r], bg_sci.trem[i, b_s]]))
            if pa.get("kinematic_extrapolation", False):
                xy_parts.append(np.concatenate([bg_reg.xy[i, b_r], bg_sci.xy[i, b_s]]))
                vel_parts.append(np.concatenate([bg_reg.vel[i, b_r], bg_sci.vel[i, b_s]]))
            else:
                c_k_parts.append(np.concatenate([bg_reg.cxy[i, b_r], bg_sci.cxy[i, b_s]]))

    if not res_parts:
        return np.zeros(cidx.size), 0

    res = np.concatenate(res_parts)
    src = np.concatenate(src_parts)
    trem = np.concatenate(trem_parts)

    if pa.get("kinematic_extrapolation", False):
        xy_raw = np.concatenate(xy_parts)
        vel_raw = np.concatenate(vel_parts)
        dt_s = np.maximum(0.0, (t0 - src) / 1000.0)
        pred_xy = xy_raw + vel_raw * dt_s[:, None]
        c_k = sim.road.cell_centroid_of(pred_xy)
    else:
        c_k = np.concatenate(c_k_parts)

    pos_noise_std = float(pa.get("srr_pos_noise_std_m", 0.0))
    if pos_noise_std > 0.0:
        c_k = c_k + sim.mac_rng.normal(0.0, pos_noise_std, size=c_k.shape)

    if use_stale:
        age_sf = (t0 - src) / sim.Tsf
        rem_eff = np.where(age_sf <= pa["T_stale_sf"], trem - age_sf, np.maximum(1.0, trem))
        kappa = np.clip(rem_eff, 0.0, Tsps) / Tsps
    else:
        # Exact superframe boundary countdown: how many superframe decrements occurred since src
        elapsed_sfs = np.floor(t0 / sim.Tsf) - np.floor(src / sim.Tsf)
        rem_now = trem - elapsed_sfs
        kappa = np.where(rem_now >= 1.0, np.clip(rem_now, 0.0, Tsps) / Tsps, 0.0)
    dseg = sim.road.dist_to(c_i, c_k)                                     # Eq. (68)
    w = kappa * np.exp(-pa["gamma_per_m"] * dseg)
    psi = np.zeros(sim.R)
    np.add.at(psi, res, w)
    pc = psi[cidx]
    rho = _normalize_rho(pc, pa)
    return rho, int(res.size)


def select_from_pool(sim, i: int, t0: float, st: dict, pool_mask: np.ndarray, record_diag: bool = True, rng=None) -> int:
    """Select a resource from ``pool_mask`` (either SPS pool or DS pool) using the unified penalty."""
    pa = sim.cfg["pasps"]
    if rng is None:
        rng = sim.mac_rng
    no_fb = sim.method == "No-Fallback"
    is_oracle = pa.get("oracle_srr_2rsl", False) or (sim.method == "PA-SPS-OracleSRR")
    nmiss_lim = pa["N_miss"] * sim.Tsf
    had_any_report = bool(np.any(np.isfinite(sim.last_report[i]))) if hasattr(sim, "last_report") else False
    all_sec_fail = bool(np.all((t0 - sim.last_report[i]) >= nmiss_lim)) if hasattr(sim, "last_report") else True

    excl = sim.local_window_any(i)                                         # Eqs. (24)-(25)
    cand = pool_mask & ~excl
    cidx = np.flatnonzero(cand)
    if cidx.size == 0:
        if not record_diag:
            cidx = np.flatnonzero(pool_mask)
        if cidx.size == 0:
            return -1                                                      # Remark 1: defer

    own_xy = st["xy"][i]                                                   # own GNSS position (local)
    own_cxy = st["cxy"][i] if "cxy" in st else None
    phi = phi_proxy(sim, i, own_xy, cidx, t0)
    cbr = cbr_score(sim, i, cidx)
    wp, wc, wo = float(pa["w_phy"]), float(pa["w_cbr"]), float(pa["w_occ"])
    if pa.get("cbr_mode", "printed") == "drop":
        wc = 0.0
        s_po = wp + wo
        if s_po > 0:
            wp, wo = wp / s_po, wo / s_po
        else:
            wp, wo = 1.0, 0.0

    # Local-only baseline weights (for PA-SPS-nSRR or fallback, and for G4-1 rho-change diagnostics)
    s_pc = wp + wc
    wp0, wc0 = (wp / s_pc, wc / s_pc) if s_pc > 0 else (1.0, 0.0)
    pen_no_rho = wp0 * phi + wc0 * cbr

    srr_active = False
    if sim.method == "PA-SPS-nSRR":
        rho = np.zeros(cidx.size)
        wp, wc, wo = wp0, wc0, 0.0                                         # Eq. (83)
    else:
        own_sec = st["gsec"][i]
        fb_scope = pa.get("fallback_scope", "own_section")
        if fb_scope == "per_section":
            fail = all_sec_fail
        else:
            fail = (t0 - sim.last_report[i, own_sec]) >= nmiss_lim
        if fail and not no_fb and not is_oracle:
            rho = np.zeros(cidx.size)                                      # Eq. (81)
            wp, wc, wo = wp0, wc0, 0.0
            if sim.in_measure and record_diag:
                sim.m.fallback_selections += 1
        else:
            rho, nrec = srr_rho(sim, i, own_xy, cidx, t0, use_stale=no_fb, own_cxy=own_cxy)
            if nrec == 0 and fb_scope == "per_section" and not no_fb and not is_oracle:
                wp, wc, wo = wp0, wc0, 0.0
                if sim.in_measure and record_diag:
                    sim.m.fallback_selections += 1
            else:
                srr_active = True
                # True No-Fallback keeps (w_phy, w_cbr, w_occ) intact and retains stale SRR entries (use_stale=True)
                if sim.in_measure and record_diag:
                    sim.m.srr_records_used += nrec
                    sim.m.srr_selections += 1

    pen = wp * phi + wc * cbr + wo * rho                                   # Eq. (72)
    beta_val = float(pa["beta"])
    logits = -beta_val * (pen - pen.min())
    p = np.exp(logits)
    p /= p.sum()                                                           # Eq. (74)

    # Use a single uniform quantile draw u in [0, 1) so CRN is strictly preserved across PA-SPS/nSRR/OracleSRR
    # and so we can log the exact counterfactual draw index idx0 without rho
    u_draw = float(rng.random())
    chosen_idx = min(cidx.size - 1, int(np.searchsorted(np.cumsum(p), u_draw, side="right")))

    if sim.in_measure and record_diag:
        sim.m.diag_selections += 1
        sim.m.phi_cand_std_sum += float(phi.std())
        sim.m.phi_cand_max_sum += float(phi.max())
        sim.m.cbr_cand_mean_sum += float(cbr.mean())
        sim.m.cbr_cand_nz_frac_sum += float((cbr > 0.0).mean())
        if srr_active:
            sim.m.rho_cand_max_sum += float(rho.max())
            sim.m.rho_cand_nz_frac_sum += float((rho > 0.0).mean())
            top1_with_rho = int(np.argmin(pen))
            top1_no_rho = int(np.argmin(pen_no_rho))
            if top1_with_rho != top1_no_rho:
                sim.m.rho_changed_top1_cnt += 1
            logits0 = -beta_val * (pen_no_rho - pen_no_rho.min())
            p0 = np.exp(logits0)
            p0 /= p0.sum()
            idx0 = min(cidx.size - 1, int(np.searchsorted(np.cumsum(p0), u_draw, side="right")))
            if chosen_idx != idx0:
                sim.m.rho_changed_draw_cnt += 1

    return int(cidx[chosen_idx])


def select(sim, i, t0, st):
    return select_from_pool(sim, i, t0, st, sim.sps_pool, record_diag=True, rng=sim.mac_rng)

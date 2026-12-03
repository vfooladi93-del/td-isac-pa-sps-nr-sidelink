# Paper mapping: Distributed section anchor election with hysteresis and SRR dissemination (Sec. III-C, Eqs. 16-18).
"""Anchor dissemination during TD-ISAC slots (Sec. III-C) and AoI / WP-C / Gate 4-6 bookkeeping."""
from __future__ import annotations

import numpy as np

from .common import stream

RECORD_BITS = 16 + 11 + 4 + 32 + 10     # ID, resource, T_rem, position, timestamp (OQ-14 assumption)


def schedule(sim):
    if not hasattr(sim, "_anch_sched"):
        nsub = sim.cfg["phy"]["N_sub"]
        risac = sim.cfg["anchor"]["R_ISAC"]
        ngroups = max(1, nsub // risac)
        nsec = sim.road.n_sections
        g = np.arange(nsec)
        sched_mode = sim.cfg["anchor"].get("schedule_mode", "cyclic_fdma")
        if sched_mode == "printed_mod":
            f = (g + 1) % nsub                   # Eq. in Sec. III-C with 1-based s
            sim._anch_sched = (f // risac, f % risac, ngroups)
        else:
            # Cyclic time-group assignment g % ngroups with orthogonal FDMA subchannel blocks (g // ngroups) % ngroups
            eff_ngroups = min(ngroups, max(1, nsec))
            grp = g % eff_ngroups
            opp = (g // eff_ngroups) % ngroups
            sim._anch_sched = (grp, opp, eff_ngroups)
    return sim._anch_sched


def disseminate(sim, t, t0, st, D, sh, succ, tx, slot, measure, pre_bcasts=None):
    cfg = sim.cfg
    N = sim.N
    pa = cfg["pasps"]
    legacy_stamp = pa["srr_record_timestamp"] == "anchor_generation"
    dedup_by_id = bool(cfg["anchor"].get("deduplicate_by_veh_id", True))
    occ_weighted = cfg["anchor"].get("schedule_mode", "cyclic_fdma") == "occ_weighted"
    txi = np.flatnonzero(tx)
    order = txi[np.argsort(slot[txi], kind="stable")]
    order_slots = slot[order]
    ptr = [0]
    n_order = order.size
    cxy_all = st.get("cxy")
    gsec = st["gsec"]
    nsec = sim.road.n_sections
    sec_eq = gsec[None, :] == np.arange(nsec)[:, None]

    # Background stream SCI overhearing ordering (if bg_load_frac > 0 and bg_sci enabled)
    has_bg = getattr(sim, "M_bg", 0) > 0 and getattr(sim, "bg_sci", None) is not None
    if has_bg:
        bg_tx = sim.bg_res >= 0
        bg_txi = np.flatnonzero(bg_tx)
        bg_slot = sim._bg_slot
        bg_order = bg_txi[np.argsort(bg_slot[bg_txi], kind="stable")]
        bg_order_slots = bg_slot[bg_order]
        bg_ptr = [0]
        n_bg_order = bg_order.size
        bg_succ = sim._bg_succ
        st_bg = sim._st_bg
        bg_owner = sim.bg_owner
    else:
        n_bg_order = 0

    def apply_sci(upto):
        p = ptr[0]
        if p < n_order and order_slots[p] < upto:
            new_p = int(np.searchsorted(order_slots, upto, side="left"))
            u_slice = order[p:new_p]
            s_slice = order_slots[p:new_p]
            dec_mat = succ[u_slice].copy()
            dec_mat[np.arange(u_slice.size), u_slice] = True
            cc, rr = np.nonzero(dec_mat)
            if rr.size:
                U_cols = u_slice[cc]
                sim.sci.t[rr, U_cols] = t0 + s_slice[cc] * sim.Tslot
                sim.sci.res[rr, U_cols] = sim.res[U_cols]
                sim.sci.trem[rr, U_cols] = sim.trem[U_cols]
                sim.sci.xy[rr, U_cols] = st["xy"][U_cols]
                if cxy_all is not None:
                    sim.sci.cxy[rr, U_cols] = cxy_all[U_cols]
                sim.sci.vel[rr, U_cols] = st["vel"][U_cols]
                if sim.sc == "C" and sim.n_hist > 0:
                    cbr_vals = np.array([float(sim.local_cbr(int(u)).mean()) for u in u_slice], dtype=float)
                    sim.sci.cbr[rr, U_cols] = cbr_vals[cc]
                else:
                    sim.sci.cbr[rr, U_cols] = 0.0
                sim.sci.gsec[rr, U_cols] = gsec[U_cols]
            ptr[0] = new_p

        if has_bg:
            bp = bg_ptr[0]
            if bp < n_bg_order and bg_order_slots[bp] < upto:
                new_bp = int(np.searchsorted(bg_order_slots, upto, side="left"))
                m_slice = bg_order[bp:new_bp]
                bs_slice = bg_order_slots[bp:new_bp]
                bcc, brr = np.nonzero(bg_succ[m_slice])
                if brr.size:
                    M_cols = m_slice[bcc]
                    B_vehs = bg_owner[M_cols]
                    sim.bg_sci.t[brr, M_cols] = t0 + bs_slice[bcc] * sim.Tslot
                    sim.bg_sci.res[brr, M_cols] = sim.bg_res[M_cols]
                    sim.bg_sci.trem[brr, M_cols] = sim.bg_trem[M_cols]
                    sim.bg_sci.cxy[brr, M_cols] = st_bg["cxy"][B_vehs]
                    sim.bg_sci.gsec[brr, M_cols] = st_bg["gsec"][B_vehs]
                bg_ptr[0] = new_bp

    if not hasattr(sim.m, "aoi_sum"):
        sim.m.aoi_sum = 0.0
        sim.m.aoi_cnt = 0
        sim.m.payload_bits = []

    cell_spans = None
    if measure and hasattr(sim.road, "footprint_cells"):
        cell_spans = 1 + (((st["lon"] - sim.road.L_v / 2.0) // sim.road.L_g) != ((st["lon"] + sim.road.L_v / 2.0) // sim.road.L_g)).astype(int)

    if pre_bcasts is not None and not (measure and sim.track_aoi) and not has_bg:
        for q, a, g, rcv in pre_bcasts:
            apply_sci(q)
            tq = t0 + q * sim.Tslot
            sci_ta = sim.sci.t[a]
            m_mask = sec_eq[g] & np.isfinite(sci_ta) & (tq - sci_ta <= 2 * sim.Tsf)
            if np.isfinite(sci_ta[a]):
                m_mask[a] = True
            members = np.flatnonzero(m_mask)
            sim.last_report[a, g] = tq
            if not np.isfinite(sim.first_report_ms[a, g]):
                sim.first_report_ms[a, g] = tq
            if measure:
                n_dedup = int(members.size)
                n_raw = int(cell_spans[members].sum()) if (cell_spans is not None and n_dedup > 0) else n_dedup
                rec_cnt = n_dedup if dedup_by_id else n_raw
                sim.m.payload_bits.append(9 * 8 + RECORD_BITS * rec_cnt)
                sim.m.anchor_dedup_veh_records += n_dedup
                sim.m.anchor_raw_cell_records += n_raw
            if rcv.size == 0 or members.size == 0:
                continue
            src = sci_ta[members]
            stamp = np.full(members.size, tq) if legacy_stamp else src
            sim.srr.merge(
                rcv, members, stamp, src, sim.sci.res[a, members], sim.sci.trem[a, members],
                sim.sci.xy[a, members], sim.sci.cxy[a, members], sim.sci.vel[a, members],
                gsec=g, bcast_t=tq,
            )
            sim.last_report[rcv, g] = tq
            new_first = ~np.isfinite(sim.first_report_ms[rcv, g])
            if np.any(new_first):
                sim.first_report_ms[rcv[new_first], g] = tq
        apply_sci(10 ** 9)
        return

    grp, opp, ngroups = schedule(sim)
    pairs = sim.anchor_pairs
    n_fdma = max(1, sim.cfg["phy"]["N_sub"] // sim.cfg["anchor"]["R_ISAC"])

    if measure:
        D_le_2rsl = D <= 2.0 * sim.Rsl
        np.fill_diagonal(D_le_2rsl, False)
        D_le_1rsl = D <= sim.Rsl
        np.fill_diagonal(D_le_1rsl, False)
        elig_2rsl_cnt = D_le_2rsl.sum(1)
        elig_1rsl_cnt = D_le_1rsl.sum(1)
    else:
        D_le_2rsl = D_le_1rsl = elig_2rsl_cnt = elig_1rsl_cnt = None

    if measure and sim.track_aoi:
        events = [(int(q), "b", j) for j, q in enumerate(sim.tdisac_slots)]
        events += [(s, "s", None) for s in range(5, 100, 10)]
        events.sort(key=lambda e: (e[0], 0 if e[1] == "s" else 1))
        near = D_le_2rsl
    else:
        events = [(int(q), "b", j) for j, q in enumerate(sim.tdisac_slots)]
        near = None

    n_pairs = len(pairs)
    for q, kind, j in events:
        apply_sci(q)
        tq = t0 + q * sim.Tslot
        if kind == "s":
            fresh = np.maximum(sim.srr.src, sim.sci.t)
            ok = near & np.isfinite(fresh)
            if ok.any():
                sim.m.aoi_sum += float((tq - fresh[ok]).sum())
                sim.m.aoi_cnt += int(ok.sum())
            continue
        if n_pairs == 0:
            continue

        if occ_weighted:
            cand_scores = []
            for idx_p in range(n_pairs):
                a_cand, g_cand = int(pairs[idx_p, 0]), int(pairs[idx_p, 1])
                sci_tc = sim.sci.t[a_cand]
                n_occ = int(np.sum(sec_eq[g_cand] & np.isfinite(sci_tc) & (tq - sci_tc <= 2 * sim.Tsf)))
                if has_bg:
                    bg_tc = sim.bg_sci.t[a_cand]
                    n_occ += int(np.sum((sim.bg_sci.gsec[a_cand] == g_cand) & np.isfinite(bg_tc) & (tq - bg_tc <= 2 * sim.Tsf)))
                last_t = float(sim.last_report[a_cand, g_cand])
                age_g = min(500.0, max(1.0, tq - last_t)) if np.isfinite(last_t) else 500.0
                cand_scores.append(((1.0 + float(n_occ)) * age_g, -g_cand, idx_p))
            cand_scores.sort(reverse=True)
            chosen_indices = [t_item[2] for t_item in cand_scores[:n_fdma]]
            act = pairs[chosen_indices]
        else:
            act = pairs[grp[pairs[:, 1]] == j % ngroups]
        if act.size == 0:
            continue

        A, active = act[:, 0], act[:, 1]
        if measure and len(sim.m.sensing_pe_samples) < 5000:
            for a_s in A:
                a_s = int(a_s)
                in_1r = np.flatnonzero(D_le_1rsl[a_s])
                if in_1r.size > 0:
                    det_ok = np.isfinite(sim.sci.t[a_s, in_1r]) & ((tq - sim.sci.t[a_s, in_1r]) <= sim.Tsf)
                    sim.m.sensing_pe_samples.append(float(1.0 - np.mean(det_ok)))
                else:
                    sim.m.sensing_pe_samples.append(0.0)

        Pq = sim.ch.rx_power_rows(A, D, sh, sim.seed, t, q)
        busy_rx = np.zeros(N, bool)
        busy_rx[A] = True                      # half duplex: broadcasting anchors cannot receive
        opp_act = np.arange(len(active)) if occ_weighted else opp[active]
        for o in np.unique(opp_act):
            sel = opp_act == o
            Ao, secs = A[sel], active[sel]
            S = Pq[sel]
            tot = S.sum(0)
            if measure and Ao.size > 1 and len(sim.m.anchor_reuse_dists_m) < 5000:
                for idx1 in range(Ao.size):
                    for idx2 in range(idx1 + 1, Ao.size):
                        sim.m.anchor_reuse_dists_m.append(float(D[int(Ao[idx1]), int(Ao[idx2])]))
            for a, g, s_row in zip(Ao, secs, S):
                a = int(a)
                g = int(g)
                sinr = s_row / (tot - s_row + sim.ch.noise_mw)
                rcv_mask = (sinr >= sim.ch.gamma_th) & ~busy_rx
                rcv = np.flatnonzero(rcv_mask)
                if measure:
                    sim.m.anchor_rx_elig_2rsl += int(elig_2rsl_cnt[a])
                    sim.m.anchor_rx_dec_2rsl += int((rcv_mask & D_le_2rsl[a]).sum())
                    sim.m.anchor_rx_elig_1rsl += int(elig_1rsl_cnt[a])
                    sim.m.anchor_rx_dec_1rsl += int((rcv_mask & D_le_1rsl[a]).sum())
                sci_ta = sim.sci.t[a]
                m_mask = sec_eq[g] & np.isfinite(sci_ta) & (tq - sci_ta <= 2 * sim.Tsf)
                if np.isfinite(sci_ta[a]):
                    m_mask[a] = True
                members = np.flatnonzero(m_mask)
                sim.last_report[a, g] = tq
                if not np.isfinite(sim.first_report_ms[a, g]):
                    sim.first_report_ms[a, g] = tq
                if measure:
                    n_dedup = int(members.size)
                    n_raw = int(cell_spans[members].sum()) if (cell_spans is not None and n_dedup > 0) else n_dedup
                    rec_cnt = n_dedup if dedup_by_id else n_raw
                    if len(sim.m.payload_bits) < 10000:
                        sim.m.payload_bits.append(9 * 8 + RECORD_BITS * rec_cnt)
                    sim.m.anchor_dedup_veh_records += n_dedup
                    sim.m.anchor_raw_cell_records += n_raw
                if rcv.size > 0:
                    sim.last_report[rcv, g] = tq
                    new_first = ~np.isfinite(sim.first_report_ms[rcv, g])
                    if np.any(new_first):
                        sim.first_report_ms[rcv[new_first], g] = tq
                    if members.size > 0:
                        src = sci_ta[members]
                        stamp = np.full(members.size, tq) if legacy_stamp else src
                        need_xv = bool(pa.get("kinematic_extrapolation", False)) or (measure and len(sim.m.srr_true_ages_ms) < 1500)
                        sim.srr.merge(
                            rcv, members, stamp, src, sim.sci.res[a, members], sim.sci.trem[a, members],
                            sim.sci.xy[a, members] if need_xv else None,
                            sim.sci.cxy[a, members],
                            sim.sci.vel[a, members] if need_xv else None,
                            gsec=g, bcast_t=tq,
                        )
                    if has_bg and getattr(sim, "bg_srr", None) is not None:
                        bg_ta = sim.bg_sci.t[a]
                        bg_mask = (sim.bg_sci.gsec[a] == g) & np.isfinite(bg_ta) & (tq - bg_ta <= 2 * sim.Tsf)
                        bg_members = np.flatnonzero(bg_mask)
                        if bg_members.size > 0:
                            bg_src = bg_ta[bg_members]
                            bg_stamp = np.full(bg_members.size, tq) if legacy_stamp else bg_src
                            sim.bg_srr.merge(
                                rcv, bg_members, bg_stamp, bg_src,
                                sim.bg_sci.res[a, bg_members], sim.bg_sci.trem[a, bg_members],
                                None, sim.bg_sci.cxy[a, bg_members],
                                None,
                                gsec=g, bcast_t=tq,
                            )
    apply_sci(10 ** 9)


def elect_local(sim, st, t):
    """Corrected election (blue Eqs. 16-18) from vehicle-local caches only (vectorized hot path)."""
    an = sim.cfg["anchor"]
    eta, dhys = float(an["eta_vel_s"]), float(an["delta_hys_m"])
    tau_max = float(an.get("tau_max_ms", 0.0))
    N = sim.N
    t0 = t * sim.Tsf
    gsec_arr = st["gsec"]
    cand_mat = np.isfinite(sim.sci.t) & ((t0 - sim.sci.t) <= sim.Tsf) & (sim.sci.gsec == gsec_arr[:, None])
    np.fill_diagonal(cand_mat, False)
    pairs = []
    xy_arr = st["xy"]
    vel_arr = st["vel"]
    prev_anch = sim.prev_anchor
    road = sim.road
    has_L = hasattr(road, "L")
    L_val = road.L if has_L else 0.0

    for i in range(N):
        g = int(gsec_arr[i])
        cand = np.flatnonzero(cand_mat[i])
        k_c = cand.size
        if k_c == 0:
            pairs.append((i, g))
            continue
        if k_c == 1 and dhys > 0.0:
            c0 = int(cand[0])
            pa_g = int(prev_anch[g])
            if pa_g == i:
                pairs.append((i, g))
                continue
            if pa_g == c0:
                continue
        n_m = k_c + 1
        members = np.empty(n_m, dtype=int)
        members[:k_c] = cand
        members[k_c] = i
        xy = np.empty((n_m, 2), dtype=float)
        xy[:k_c] = sim.sci.xy[i, cand]
        xy[k_c] = xy_arr[i]
        vel = np.empty((n_m, 2), dtype=float)
        vel[:k_c] = sim.sci.vel[i, cand]
        vel[k_c] = vel_arr[i]

        dx = np.abs(xy[:, None, 0] - xy[None, :, 0])
        if has_L:
            dx = np.minimum(dx, L_val - dx)
        dy = xy[:, None, 1] - xy[None, :, 1]
        dm = np.sqrt(dx * dx + dy * dy).sum(axis=1)
        inv_m = 1.0 / n_m
        dv0 = vel[:, 0] - vel[:, 0].sum() * inv_m
        dv1 = vel[:, 1] - vel[:, 1].sum() * inv_m
        v_dev = np.sqrt(dv0 * dv0 + dv1 * dv1)
        cost = dm + eta * v_dev - dhys * (members == prev_anch[g])
        c_min = cost.min()
        tied_mask = np.abs(cost - c_min) <= 1e-9
        if int(tied_mask.sum()) == 1:
            if bool(tied_mask[k_c]):
                pairs.append((i, g))
            continue
        tied = members[tied_mask]
        sid = segid_of(sim, xy[tied_mask])
        tied = tied[sid == sid.max()]
        if tied.min() == i:
            pairs.append((i, g))

    pairs = np.array(pairs, int).reshape(-1, 2)
    if tau_max > 0.0 and len(pairs):
        bo_rng = stream(sim.seed, "anchor_backoff", t)
        keep = np.ones(len(pairs), dtype=bool)
        for g in np.unique(pairs[:, 1]):
            idxs = np.flatnonzero(pairs[:, 1] == g)
            if idxs.size <= 1:
                continue
            cand_v = pairs[idxs, 0]
            taus = np.array([
                0.0 if int(v) == int(prev_anch[g]) else float(bo_rng.uniform(0.0, tau_max))
                for v in cand_v
            ])
            min_tau = float(taus.min())
            for local_i, v in enumerate(cand_v):
                if taus[local_i] - min_tau >= 0.15:
                    keep[idxs[local_i]] = False
        pairs = pairs[keep]
    return pairs


def section_of(sim, xy):
    road = sim.road
    xy = np.atleast_2d(xy)
    if hasattr(road, "L"):
        sec, _ = road.psi(np.zeros(len(xy), int), xy[:, 0] % road.L)
        return road.global_section(np.zeros(len(xy), int), sec)
    on_ew = np.abs(xy[:, 1]) <= np.abs(xy[:, 0])
    s = np.where(on_ew, xy[:, 0], xy[:, 1])
    area = np.where(on_ew, np.where(s >= 0, 0, 2), np.where(s >= 0, 1, 3))
    sec, _ = road.psi(area, np.minimum(np.abs(s), road.half - 1e-6))
    return road.global_section(area, sec)


def segid_of(sim, xy):
    road = sim.road
    xy = np.atleast_2d(xy)
    if hasattr(road, "L"):
        sec, m = road.psi(np.zeros(len(xy), int), xy[:, 0] % road.L)
        row = np.clip(np.round(xy[:, 1] / road.w).astype(int), 0, road.lane_groups * road.lanes_per_group - 1)
        return road.segid(row // road.lanes_per_group, row % road.lanes_per_group, m)
    on_ew = np.abs(xy[:, 1]) <= np.abs(xy[:, 0])
    s = np.where(on_ew, xy[:, 0], xy[:, 1])
    area = np.where(on_ew, np.where(s >= 0, 0, 2), np.where(s >= 0, 1, 3))
    _, m = road.psi(area, np.minimum(np.abs(s), road.half - 1e-6))
    return road.segid(np.zeros(len(xy), int), np.zeros(len(xy), int), m)

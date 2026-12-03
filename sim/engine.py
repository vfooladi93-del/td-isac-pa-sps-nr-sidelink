# Paper mapping: Core discrete-event superframe engine (Sec. III-A/B, Table III, TD-ISAC/SPS/DS pools).
"""Superframe-level event simulator for NR Mode 2 SPS/DS with TD-ISAC dissemination.

Supports all Stage 0, Stage 1 Gate 1, Stage 1 Gate 2, and Stage 1 Gate 3 mechanisms:
- Periodic CAM (SPS) and aperiodic DENM-like (DS) traffic in Scenarios A, B, C (B1-B4)
- Demand-sized delta_DS and sensitivity sweeps (B2, Gate 3 C2)
- Configurable TD-ISAC sensing slot count Q in {5, 10, 20} (Gate 3 C1)
- Physical background channel load bg_load_frac in {0, 20, 40, 60%} (Gate 3 WP-I1)
- Baselines: NR-Std (a: random), NR-Std (b: 3GPP lowest-20% RSSI), NR-Std-PARTITIONED,
  CooSPS, Geo-SPS (WP-E1/WP-H), PA-SPS-nSRR, Fixed-Split, No-Fallback, No-Relay, PA-SPS
- Separate Stage 1 SCI exclusion vs full-energy RSSI sensing scope for CBR and phi (C1-C3)
- Configurable PDR evaluation range pdr_range_m (R1, WP-I1)
- WP-C anchor diagnostics (election switches, handover gaps, cold-start time, decode ratio,
  reuse distance, multi-cell vehicle ID deduplication)
- WP-D mobility/AoI position error and cell mismatch diagnostics
- WP-E2 Scenario C multi-hop DS relay forwarding with finite FIFO buffer (C=10, R_max=3, T_hold=3 SF)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import Channel
from .common import db2lin, stream
from .road import make_road
from .superframe import pattern_from_tdisac, uniform_pattern


@dataclass
class Metrics:
    # Periodic SPS metrics
    pairs: int = 0
    succ: int = 0
    hd: int = 0
    hidden_fail: int = 0
    prop_fail: int = 0
    sensed_col_fail: int = 0
    packets: int = 0
    pkt_all_ok: int = 0
    hidden_pkt: int = 0
    deferred_pairs: int = 0
    pir_ms: list = field(default_factory=list)
    per_sf_pdr: list = field(default_factory=list)
    per_sf_hn: list = field(default_factory=list)
    aoi_samples: list = field(default_factory=list)
    n_selections: int = 0
    n_deferrals: int = 0
    # Aperiodic DS metrics (B1-B4)
    ds_generated_pkts: int = 0
    ds_tx_pkts: int = 0
    ds_Deferred_pkts: int = 0
    ds_pairs: int = 0
    ds_succ: int = 0
    ds_hd: int = 0
    ds_hidden_fail: int = 0
    ds_pkt_all_ok: int = 0
    ds_hidden_pkt: int = 0
    ds_latencies_ms: list = field(default_factory=list)
    # Scenario C Multi-hop Relay metrics (WP-E2/E3)
    relay_source_pkts: int = 0
    relay_delivered_pkts: int = 0
    relay_dropped_buffer: int = 0
    relay_dropped_retries: int = 0
    relay_dropped_hold: int = 0
    relay_dropped_no_route: int = 0
    relay_e2e_delays_ms: list = field(default_factory=list)
    relay_hop_counts: list = field(default_factory=list)
    # Anchor & SRR metrics (WP-C, WP-D, WP-A6)
    anchor_switches: int = 0
    anchor_sections_sf: int = 0
    anchor_missing_sf: int = 0
    anchor_duplicate_sf: int = 0
    anchor_handover_gaps_sf: list = field(default_factory=list)
    anchor_rx_elig_1rsl: int = 0
    anchor_rx_dec_1rsl: int = 0
    anchor_rx_elig_2rsl: int = 0
    anchor_rx_dec_2rsl: int = 0
    anchor_reuse_dists_m: list = field(default_factory=list)
    anchor_dedup_veh_records: int = 0
    anchor_raw_cell_records: int = 0
    srr_records_used: int = 0
    srr_selections: int = 0
    fallback_selections: int = 0
    # Selector diagnostics (WP-A1/A2/A3 & Gate 2 C1-C3)
    diag_selections: int = 0
    phi_cand_std_sum: float = 0.0
    phi_cand_max_sum: float = 0.0
    cbr_cand_mean_sum: float = 0.0
    cbr_cand_nz_frac_sum: float = 0.0
    rho_cand_max_sum: float = 0.0
    rho_cand_nz_frac_sum: float = 0.0
    # SRR coverage, age, and WP-D mobility position/cell error statistics
    srr_2rsl_total: int = 0
    srr_2rsl_known_all: int = 0
    srr_2rsl_in_srr_exact: int = 0
    srr_hid_total: int = 0
    srr_hid_in_srr_any: int = 0
    srr_hid_in_srr_exact: int = 0
    srr_coch_2rsl_total: int = 0
    srr_coch_2rsl_in_srr: int = 0
    srr_coch_hid_total: int = 0
    srr_coch_hid_in_srr: int = 0
    srr_true_ages_ms: list = field(default_factory=list)
    srr_stamp_ages_ms: list = field(default_factory=list)
    srr_pos_err_static_m: list = field(default_factory=list)
    srr_pos_err_extrap_m: list = field(default_factory=list)
    srr_cell_eval_cnt: int = 0
    srr_cell_mismatch_static_cnt: int = 0
    srr_cell_mismatch_extrap_cnt: int = 0
    # Gate 4 event-level diagnostics (G4-1 to G4-7)
    rho_changed_top1_cnt: int = 0
    rho_changed_draw_cnt: int = 0
    sensing_pe_samples: list = field(default_factory=list)
    comm_slot_waits_ms: list = field(default_factory=list)
    sec_srr_ages_ms: dict = field(default_factory=dict)
    relay_wait_queue_ms: list = field(default_factory=list)
    relay_wait_slot_tax_ms: list = field(default_factory=list)
    relay_wait_ds_pool_ms: list = field(default_factory=list)
    relay_wait_retry_ms: list = field(default_factory=list)
    geo_pi_correct_cnt: int = 0
    geo_pi_same_cnt: int = 0
    geo_pi_eval_total: int = 0


def _partition_comm_resources(allowed: np.ndarray, res_grp: np.ndarray, res_slot: np.ndarray, delta_ds: float):
    """Partition allowed communication resources into disjoint (sps_pool, ds_pool)."""
    comm_idx = np.flatnonzero(allowed)
    n_comm = comm_idx.size
    if n_comm == 0 or delta_ds <= 0.0:
        return allowed.copy(), allowed.copy()
    n_ds = max(1, min(n_comm - 1, int(round(delta_ds * n_comm))))
    n_sps = n_comm - n_ds
    order = np.lexsort((res_slot[comm_idx], res_grp[comm_idx]))
    ordered = comm_idx[order]
    sps_pool = np.zeros_like(allowed, dtype=bool)
    ds_pool = np.zeros_like(allowed, dtype=bool)
    sps_pool[ordered[:n_sps]] = True
    ds_pool[ordered[n_sps:]] = True
    return sps_pool, ds_pool


def _resolve_tdisac_slots(cfg: dict, method: str, pattern_tdisac, Ns: int) -> np.ndarray:
    """Resolve TD-ISAC slot indices for PA-SPS or Fixed-Split under configurable Q_tdisac."""
    if pattern_tdisac is not None:
        return np.asarray(list(pattern_tdisac), dtype=int)
    sf_cfg = cfg["superframe"]
    q_override = sf_cfg.get("Q_tdisac", None)
    if method == "Fixed-Split":
        q_fix = int(q_override) if q_override is not None else len(sf_cfg["fixed_split_tdisac_slots"])
        if q_override is None and "fixed_split_tdisac_slots" in sf_cfg:
            return np.asarray(list(sf_cfg["fixed_split_tdisac_slots"]), dtype=int)
        x_u = uniform_pattern(q_fix, Ns, offset=0)
        return np.flatnonzero(x_u == 0)
    if q_override is not None:
        q_val = int(q_override)
        if q_val == 0:
            return np.array([], dtype=int)
        if q_val == 20:
            if sf_cfg.get("use_c2_feasible_x_star", False):
                return np.asarray(list(sf_cfg["x_star_c2_feasible_slots"]), dtype=int)
            return np.asarray(list(sf_cfg["x_star_tdisac_slots"]), dtype=int)
        x_q = uniform_pattern(q_val, Ns, offset=2)
        return np.flatnonzero(x_q == 0)
    if sf_cfg.get("use_c2_feasible_x_star", False):
        return np.asarray(list(sf_cfg["x_star_c2_feasible_slots"]), dtype=int)
    return np.asarray(list(sf_cfg["x_star_tdisac_slots"]), dtype=int)


class Simulation:
    def __init__(self, cfg, scenario, N, seed, method, pattern_tdisac=None, outage=None,
                 record_per_sf=False, n_sf=None, warmup=None, collect_rate=False, track_aoi=False):
        self.cfg, self.sc, self.N, self.seed, self.method = cfg, scenario, N, seed, method
        self.road = make_road(cfg, scenario)
        self.ch = Channel(cfg)
        p, mac = cfg["phy"], cfg["mac"]
        self.Ns = cfg["superframe"]["N_s"]
        self.Tsf = cfg["superframe"]["T_SF_ms"]
        self.Tslot = cfg["superframe"]["T_slot_ms"]
        self.G = max(1, p["N_sub"] // p["subchannels_per_cam"])
        self.R = self.Ns * self.G
        self.res_slot = np.arange(self.R) // self.G
        self.res_grp = np.arange(self.R) % self.G
        self.Rsl = float(p["R_SL_m"])
        self.Rpdr = float(p.get("pdr_range_m") or self.Rsl)
        self.thr_busy = db2lin(mac["theta_busy_dBm"])
        self.vis_disk = p.get("sensing_visibility", "power") == "disk_RSL"
        self.K = mac["K_sense_sf"]
        self.n_sf = n_sf if n_sf is not None else cfg["run"]["n_superframes"]
        self.warm = warmup if warmup is not None else cfg["run"]["warmup_superframes"]
        self.outage = outage
        self.record_per_sf = record_per_sf
        self.collect_rate = collect_rate
        self.track_aoi = track_aoi
        self.in_measure = False
        self.rate_samples = []
        self.fail_samples = []

        self.is_pa = method in ("PA-SPS", "PA-SPS-nSRR", "PA-SPS-OracleSRR", "Fixed-Split", "No-Fallback", "No-Relay")
        self.uses_srr = self.is_pa and method not in ("PA-SPS-nSRR", "PA-SPS-OracleSRR")
        sl = _resolve_tdisac_slots(cfg, method, pattern_tdisac, self.Ns)
        eq_mode = mac.get("equal_pool_mode", None)

        # Determine active slot vector self.x
        if eq_mode in ("matched_budget_Q5", "matched_budget_Q10"):
            q_match = 5 if eq_mode == "matched_budget_Q5" else 10
            x_q = uniform_pattern(q_match, self.Ns, offset=2)
            sl_match = np.flatnonzero(x_q == 0)
            self.x = pattern_from_tdisac(sl_match, self.Ns)
            self.tdisac_slots = np.flatnonzero(self.x == 0) if self.is_pa else np.array([], dtype=int)
        elif eq_mode in ("80_slots_1120", "80_slots_1600", "80_slots_nr1600_pa1120"):
            self.x = pattern_from_tdisac(sl, self.Ns)
            self.tdisac_slots = np.flatnonzero(self.x == 0) if self.is_pa else np.array([], dtype=int)
        elif eq_mode in ("100_slots_1400_notax", "100_slots_2000_notax"):
            self.x = np.ones(self.Ns, np.int8)
            self.tdisac_slots = np.asarray(list(sl), dtype=int) if self.is_pa else np.array([], dtype=int)
        elif eq_mode == "100_slots_q0":
            self.x = np.ones(self.Ns, np.int8)
            self.tdisac_slots = np.array([], dtype=int)
        else:
            if self.is_pa:
                self.x = pattern_from_tdisac(sl, self.Ns)
            else:
                self.x = np.ones(self.Ns, np.int8)
            self.tdisac_slots = np.flatnonzero(self.x == 0)

        allowed = self.x[self.res_slot] == 1
        total_comm_units = int(allowed.sum())

        # Determine effective delta_DS (B2/C2 demand-sized vs fixed)
        lam_ds = float(cfg["traffic"].get("ds_rate_pkt_per_sf_per_veh", 0.1))
        if mac.get("delta_DS_mode", "fixed") == "demand_sized":
            k_ds = float(mac.get("delta_DS_k", 1.5))
            ds_demand_units = float(N) * lam_ds
            self.effective_delta_DS = float(np.clip(k_ds * ds_demand_units / max(1, total_comm_units), 0.02, 0.30))
        else:
            self.effective_delta_DS = float(mac["delta_DS"])

        # Construct SPS and DS pools
        if eq_mode in ("80_slots_1120", "matched_budget_Q5", "matched_budget_Q10"):
            self.sps_pool, self.ds_pool = _partition_comm_resources(allowed, self.res_grp, self.res_slot, self.effective_delta_DS)
        elif eq_mode == "80_slots_1600":
            self.sps_pool = allowed.copy()
            self.ds_pool = allowed.copy()
        elif eq_mode == "80_slots_nr1600_pa1120":
            if self.is_pa:
                self.sps_pool, self.ds_pool = _partition_comm_resources(allowed, self.res_grp, self.res_slot, self.effective_delta_DS)
            else:
                self.sps_pool = allowed.copy()
                self.ds_pool = allowed.copy()
        elif eq_mode == "100_slots_1400_notax":
            self.sps_pool, self.ds_pool = _partition_comm_resources(allowed, self.res_grp, self.res_slot, self.effective_delta_DS)
        elif eq_mode in ("100_slots_2000_notax", "100_slots_q0"):
            self.sps_pool = allowed.copy()
            self.ds_pool = allowed.copy()
        else:
            use_part = self.is_pa or (method == "NR-Std-PARTITIONED") or bool(mac.get("nr_std_uses_partition", False))
            if use_part and mac.get("ds_pool_partition", "by_subchannel") == "by_subchannel":
                self.sps_pool, self.ds_pool = _partition_comm_resources(allowed, self.res_grp, self.res_slot, self.effective_delta_DS)
            else:
                self.sps_pool = allowed.copy()
                self.ds_pool = allowed.copy()

        # Enable DS traffic in Scenario B (when configured per B1) or Scenario C
        self.enable_ds = bool(mac.get("enable_ds_in_B", False)) if scenario == "B" else (scenario == "C" and bool(mac.get("enable_ds_in_C", True)))
        self.enable_relay = (scenario == "C") and self.enable_ds and (method != "No-Relay")

        self.veh = self.road.init_vehicles(seed, N)
        rng_tag = "NR-Std" if method in ("NR-Std", "NR-Std (a)") else method
        self.mac_rng = stream(seed, "mac_" + rng_tag)
        self.ds_sel_rng = stream(seed, "ds_sel_" + rng_tag)
        self.res = -np.ones(N, int)
        self.trem = np.zeros(N, int)
        self.busy = np.zeros((self.K, N, self.R), bool)

        # Physical background channel load (Gate 3 WP-I1)
        # Use fixed 80-slot reference comm mask so M_bg and N_bg are identical across Q in {5, 10, 20} and all methods
        self.bg_load_frac = float(p.get("bg_load_frac", 0.0))
        if self.bg_load_frac > 0.0:
            bg_scale = bool(p.get("bg_scale_with_N", True))
            bg_n_ref = float(p.get("bg_N_ref", 60.0))
            eff_bg = self.bg_load_frac * (float(N) / bg_n_ref) if bg_scale else self.bg_load_frac
            eff_bg = float(np.clip(eff_bg, 0.0, 0.85))
            x_bg_ref = pattern_from_tdisac(cfg["superframe"]["x_star_tdisac_slots"], self.Ns)
            self.bg_comm_mask = (x_bg_ref[self.res_slot] == 1) & (self.x[self.res_slot] == 1)
            if not np.any(self.bg_comm_mask):
                self.bg_comm_mask = (self.x[self.res_slot] == 1)
            n_bg_ref = int((x_bg_ref[self.res_slot] == 1).sum())
            self.M_bg = int(round(eff_bg * max(1, n_bg_ref)))
        else:
            self.M_bg = 0
            self.bg_comm_mask = None

        need_rssi = (
            self.is_pa
            or bool(mac.get("nr_std_20pct_rule", False))
            or method in ("NR-Std (b)", "NR-Std-3GPP", "NR-Std-20pct", "CooSPS-20pct")
        )
        self.rssi = np.zeros((self.K, N, self.R), np.float32) if need_rssi else None
        self.rssi_in_range = np.zeros((self.K, N, self.R), np.float32) if need_rssi else None
        self.rssi_all = np.zeros((self.K, N, self.R), np.float32) if need_rssi else None
        self.busy_all = np.zeros((self.K, N, self.R), bool) if need_rssi else None
        self.n_hist = 0
        self.m = Metrics()
        self.last_succ = -np.ones((N, N))

        if method in ("CooSPS", "CooSPS-20pct"):
            self.excl_snap = np.zeros((self.K, N, self.R), bool)
            self.dec_ring = np.zeros((self.K, N, N), bool)

        from . import anchor, srr
        self.anchor_mod, self.srr_mod = anchor, srr
        self.sci = srr.SciCache(N)
        if self.is_pa:
            self.srr = srr.Registry(N)
            nsec = self.road.n_sections
            self.last_report = np.full((N, nsec), -np.inf)
            self.first_report_ms = np.full((N, nsec), np.nan)
            self.prev_anchor = -np.ones(nsec, int)
            self.sec_unavail_streak = np.zeros(nsec, int)

        if self.M_bg > 0:
            self.N_bg = min(self.M_bg, max(24, N))
            self.bg_veh = self.road.init_vehicles(seed + 777777, self.N_bg)
            self.bg_owner = np.arange(self.M_bg, dtype=int) % self.N_bg
            self.bg_res = -np.ones(self.M_bg, dtype=int)
            self.bg_trem = np.zeros(self.M_bg, dtype=int)
            inc_bg_srr = bool(cfg.get("pasps", {}).get("include_bg_in_srr", False))
            self.bg_sci = srr.SciCache(N, self.M_bg) if (self.is_pa and inc_bg_srr) else None
            self.bg_srr = srr.Registry(N, self.M_bg) if (self.is_pa and inc_bg_srr) else None
        else:
            self.N_bg = 0
            self.bg_sci = None
            self.bg_srr = None

        if self.sc == "C":
            self.relay_buffers = [[] for _ in range(N)]

    # ------------------------------------------------------------------
    def local_window_any(self, i):
        n = min(self.n_hist, self.K)
        if n == 0:
            return np.zeros(self.R, bool)
        return self.busy[:n, i, :].any(0)

    def local_cbr(self, i, cidx=None):
        n = min(self.n_hist, self.K)
        if n == 0:
            return np.zeros(self.R if cidx is None else len(cidx))
        row = self.busy[:n, i, :].sum(0) * (1.0 / n)
        return row if cidx is None else row[cidx]

    def local_cbr_all(self, i, cidx=None):
        """Gate 2 C1: fraction of K_sense window where full-energy RSSI > theta_busy."""
        n = min(self.n_hist, self.K)
        if n == 0 or self.busy_all is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        row = self.busy_all[:n, i, :].sum(0) * (1.0 / n)
        return row if cidx is None else row[cidx]

    def local_cbr_threshold(self, i, thr_mw, cidx=None):
        n = min(self.n_hist, self.K)
        if n == 0 or self.rssi is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        if cidx is None:
            return (self.rssi[:n, i, :] > thr_mw).mean(0)
        return (self.rssi[:n, i, cidx] > thr_mw).mean(0)

    def local_cbr_all_threshold(self, i, thr_mw, cidx=None):
        n = min(self.n_hist, self.K)
        if n == 0 or self.rssi_all is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        if cidx is None:
            return (self.rssi_all[:n, i, :] > thr_mw).mean(0)
        return (self.rssi_all[:n, i, cidx] > thr_mw).mean(0)

    def _raw_rssi_window(self, i, n):
        return self.rssi[:n, i, :]

    def local_mean_rssi(self, i, cidx=None):
        n = min(self.n_hist, self.K)
        if n == 0 or self.rssi is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        row = self.rssi[:n, i, :].sum(0, dtype=np.float64) * (1.0 / n)
        return row if cidx is None else row[cidx]

    def local_mean_rssi_all(self, i, cidx=None):
        """Gate 2 C1 / C4: window-mean linear RSSI from ALL transmitters over K_sense."""
        n = min(self.n_hist, self.K)
        if n == 0 or self.rssi_all is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        row = self.rssi_all[:n, i, :].sum(0, dtype=np.float64) * (1.0 / n)
        return row if cidx is None else row[cidx]

    def local_busy_rssi(self, i, cidx=None):
        """Above-threshold energy only (printed version of I_hat where sub-threshold energy is ignored)."""
        n = min(self.n_hist, self.K)
        if n == 0 or self.rssi is None:
            return np.zeros(self.R if cidx is None else len(cidx))
        if cidx is None:
            r = self.rssi[:n, i, :].astype(float) * self.busy[:n, i, :]
            return r.mean(0)
        r = self.rssi[:n, i, cidx].astype(float) * self.busy[:n, i, cidx]
        return r.mean(0)

    # ------------------------------------------------------------------
    def run(self, trace=None):
        for t in range(self.n_sf):
            self.step(t, trace[t] if trace is not None else None)
        return self.m

    def _step_background_reservations(self, t: int, D_bg_to_fg: np.ndarray, D_bg_bg: np.ndarray):
        """Update persistent background sidelink SPS reservations avoiding in-range (<= R_SL) conflicts."""
        bg_rng = stream(self.seed, "bg_mac", t)
        mac = self.cfg["mac"]
        t_sps_bg = int(mac.get("T_SPS_bg_sf", 40))
        p_re_bg = float(mac.get("p_re_bg", 0.02))
        need_bg = (self.bg_res < 0) | (self.bg_trem <= 0) | (bg_rng.random(self.M_bg) < p_re_bg)
        if not np.any(need_bg):
            return
        comm_cands = np.flatnonzero(self.bg_comm_mask)
        fg_active = self.res >= 0
        fg_near_mat = D_bg_to_fg <= self.Rsl
        bg_near_mat = D_bg_bg <= self.Rsl
        for m in np.flatnonzero(need_bg):
            b = int(self.bg_owner[m])
            excl = np.zeros(self.R, dtype=bool)
            fg_near = fg_active & fg_near_mat[b]
            if np.any(fg_near):
                excl[self.res[fg_near]] = True
            bg_active = (self.bg_res >= 0) & bg_near_mat[b, self.bg_owner]
            bg_active[m] = False
            if np.any(bg_active):
                excl[self.bg_res[bg_active]] = True
            avail = comm_cands[~excl[comm_cands]]
            if avail.size == 0:
                avail = comm_cands
            self.bg_res[m] = int(avail[bg_rng.integers(avail.size)])
            self.bg_trem[m] = t_sps_bg

    def _record_srr_coverage_at_selection(self, i, t0, D, st):
        """WP-A6 & WP-D: passive diagnostic of SRR coverage, age, position error, and cell mismatch."""
        pa = self.cfg["pasps"]
        lim = pa["T_stale_sf"] * self.Tsf
        reg, sci = self.srr, self.sci
        d_i = D[i]
        active_tx = self.res >= 0
        active_tx[i] = False

        in_2rsl = active_tx & (d_i <= 2.0 * self.Rsl)
        in_hid = active_tx & (d_i > self.Rsl) & (d_i <= 2.0 * self.Rsl)

        reg_fresh = (reg.res[i] >= 0) & np.isfinite(reg.stamp[i]) & ((t0 - reg.stamp[i]) <= lim)
        sci_fresh = (sci.res[i] >= 0) & np.isfinite(sci.t[i]) & ((t0 - sci.t[i]) <= lim)

        reg_exact = reg_fresh & (reg.res[i] == self.res)
        sci_exact = sci_fresh & (sci.res[i] == self.res)
        known_exact = reg_exact | sci_exact

        self.m.srr_2rsl_total += int(in_2rsl.sum())
        self.m.srr_2rsl_known_all += int((in_2rsl & known_exact).sum())
        self.m.srr_2rsl_in_srr_exact += int((in_2rsl & reg_exact).sum())

        self.m.srr_hid_total += int(in_hid.sum())
        self.m.srr_hid_in_srr_any += int((in_hid & reg_fresh).sum())
        self.m.srr_hid_in_srr_exact += int((in_hid & reg_exact).sum())

        if self.M_bg > 0 and self.bg_srr is not None:
            d_bg_i = self._D_bg_to_fg[self.bg_owner, i]
            bg_act = self.bg_res >= 0
            bg_2rsl = bg_act & (d_bg_i <= 2.0 * self.Rsl)
            bg_hid = bg_act & (d_bg_i > self.Rsl) & (d_bg_i <= 2.0 * self.Rsl)
            bg_reg_fresh = (self.bg_srr.res[i] >= 0) & np.isfinite(self.bg_srr.stamp[i]) & ((t0 - self.bg_srr.stamp[i]) <= lim)
            bg_sci_fresh = (self.bg_sci.res[i] >= 0) & np.isfinite(self.bg_sci.t[i]) & ((t0 - self.bg_sci.t[i]) <= lim)
            bg_reg_ex = bg_reg_fresh & (self.bg_srr.res[i] == self.bg_res)
            bg_sci_ex = bg_sci_fresh & (self.bg_sci.res[i] == self.bg_res)
            self.m.srr_2rsl_total += int(bg_2rsl.sum())
            self.m.srr_2rsl_known_all += int((bg_2rsl & (bg_reg_ex | bg_sci_ex)).sum())
            self.m.srr_2rsl_in_srr_exact += int((bg_2rsl & bg_reg_ex).sum())
            self.m.srr_hid_total += int(bg_hid.sum())
            self.m.srr_hid_in_srr_any += int((bg_hid & bg_reg_fresh).sum())
            self.m.srr_hid_in_srr_exact += int((bg_hid & bg_reg_ex).sum())

        srr_in_2rsl = np.flatnonzero(in_2rsl & reg_fresh)
        if srr_in_2rsl.size and len(self.m.srr_true_ages_ms) < 1500:
            ages_ms = t0 - reg.src[i, srr_in_2rsl]
            bcast_ts = np.where(np.isfinite(reg.bcast_t[i, srr_in_2rsl]), reg.bcast_t[i, srr_in_2rsl], reg.stamp[i, srr_in_2rsl])
            stamp_ages_ms = t0 - bcast_ts
            self.m.srr_true_ages_ms.extend(ages_ms.tolist())
            self.m.srr_stamp_ages_ms.extend(stamp_ages_ms.tolist())
            g_secs = reg.gsec[i, srr_in_2rsl]
            for g_val, a_val in zip(g_secs.tolist(), ages_ms.tolist()):
                if g_val >= 0:
                    self.m.sec_srr_ages_ms.setdefault(int(g_val), []).append(float(a_val))

            true_xy = st["xy"][srr_in_2rsl]
            cached_xy = reg.xy[i, srr_in_2rsl]
            cached_vel = reg.vel[i, srr_in_2rsl]
            extrap_xy = cached_xy + cached_vel * (np.maximum(0.0, ages_ms)[:, None] / 1000.0)

            dx_s = np.abs(true_xy[:, 0] - cached_xy[:, 0])
            if hasattr(self.road, "L"):
                dx_s = np.minimum(dx_s, self.road.L - dx_s)
            err_stat = np.sqrt(dx_s ** 2 + (true_xy[:, 1] - cached_xy[:, 1]) ** 2)
            dx_e = np.abs(true_xy[:, 0] - extrap_xy[:, 0])
            if hasattr(self.road, "L"):
                dx_e = np.minimum(dx_e, self.road.L - dx_e)
            err_ext = np.sqrt(dx_e ** 2 + (true_xy[:, 1] - extrap_xy[:, 1]) ** 2)
            self.m.srr_pos_err_static_m.extend(err_stat.tolist())
            self.m.srr_pos_err_extrap_m.extend(err_ext.tolist())

            true_cxy = st["cxy"][srr_in_2rsl] if "cxy" in st else self.road.cell_centroid_of(true_xy)
            stat_cxy = reg.cxy[i, srr_in_2rsl]
            ext_cxy = self.road.cell_centroid_of(extrap_xy)
            mismatch_stat = ((true_cxy[:, 0] - stat_cxy[:, 0]) ** 2 + (true_cxy[:, 1] - stat_cxy[:, 1]) ** 2) > 1e-6
            mismatch_ext = ((true_cxy[:, 0] - ext_cxy[:, 0]) ** 2 + (true_cxy[:, 1] - ext_cxy[:, 1]) ** 2) > 1e-6
            self.m.srr_cell_eval_cnt += int(srr_in_2rsl.size)
            self.m.srr_cell_mismatch_static_cnt += int(mismatch_stat.sum())
            self.m.srr_cell_mismatch_extrap_cnt += int(mismatch_ext.sum())

    def _select_ds_resource(self, i: int, t0: float, st: dict, forbidden_slots: set[int]) -> int:
        """Select a dynamic resource from self.ds_pool avoiding forbidden_slots (half-duplex)."""
        slot_mask = np.ones(self.R, dtype=bool)
        if forbidden_slots:
            for s in forbidden_slots:
                slot_mask &= (self.res_slot != s)
        pool_i = self.ds_pool & slot_mask
        if not pool_i.any():
            return -1
        if self.is_pa and self.cfg["pasps"].get("ds_pool_unified_selector", True):
            from .pa_sps import select_from_pool
            return select_from_pool(self, i, t0, st, pool_i, record_diag=False, rng=self.ds_sel_rng)
        if self.is_pa:
            cand = pool_i & ~self.local_window_any(i)
            cidx = np.flatnonzero(cand)
            if cidx.size == 0:
                return -1
            return int(cidx[self.ds_sel_rng.integers(cidx.size)])
        if self.method in ("NR-Std", "NR-Std (a)", "NR-Std (b)", "NR-Std-3GPP", "NR-Std-20pct", "NR-Std-PARTITIONED"):
            from baselines.nr_std import select_from_pool
            return select_from_pool(self, i, pool_i)
        cand = pool_i & ~self.local_window_any(i)
        cidx = np.flatnonzero(cand)
        if cidx.size == 0:
            cidx = np.flatnonzero(pool_i)
        return int(cidx[self.mac_rng.integers(cidx.size)]) if cidx.size else -1

    def _select_relay_next_hop(self, i: int, dst: int, t0: float, st: dict) -> int:
        """Eqs. (78)-(80): select progressing relay candidate k* from locally known neighbours."""
        sci_ti = self.sci.t[i]
        fresh = np.isfinite(sci_ti) & ((t0 - sci_ti) <= self.Tsf)
        fresh[i] = False
        nb = np.flatnonzero(fresh)
        if nb.size == 0:
            return -1
        own_xy = st["xy"][i]
        dst_xy = st["xy"][dst]
        d_id = float(self.road.dist_to(dst_xy, own_xy[None, :])[0])
        nb_xy = self.sci.xy[i, nb]
        d_ik = self.road.dist_to(own_xy, nb_xy)
        in_r = d_ik <= self.Rsl
        nb = nb[in_r]
        nb_xy = nb_xy[in_r]
        if nb.size == 0:
            return -1
        if dst in nb:
            return int(dst)
        d_kd = self.road.dist_to(dst_xy, nb_xy)
        prog = d_kd < (d_id - 1e-6)
        cand = nb[prog]
        d_kd_cand = d_kd[prog]
        if cand.size == 0:
            return -1
        alpha_cbr = float(self.cfg["relay"].get("alpha_CBR", 0.5))
        cbr_k = self.sci.cbr[i, cand]
        scores = alpha_cbr * cbr_k + (1.0 - alpha_cbr) * (d_kd_cand / self.Rsl)
        order = np.lexsort((cand, np.round(scores, 9)))
        return int(cand[order[0]])

    def step(self, t, trace_step=None):
        N, cfg = self.N, self.cfg
        t0 = t * self.Tsf
        st_bg = D_bg_to_fg = D_bg_bg = P_bg_to_fg = None
        if trace_step is not None:
            if len(trace_step) == 10:
                st, D, sh, P, pre_pairs, pre_bcasts_map, st_bg, D_bg_to_fg, D_bg_bg, P_bg_to_fg = trace_step
            else:
                st, D, sh, P, pre_pairs, pre_bcasts_map = trace_step
        else:
            st = self.road.state(self.veh, t0 / 1000.0)
            D = self.road.pairwise_distance(st["xy"])
            sh = self.ch.shadow_db(self.seed, t, N)
            P = self.ch.rx_power(D, sh, self.ch.fading(self.seed, "fade", t, N))
            st["gsec"] = self.road.global_section(st["area"], st["sec"])
            if self.is_pa:
                st["cxy"] = self.road.cell_centroid_of(st["xy"])
            pre_pairs, pre_bcasts_map = None, None
        self.gt = dict(st=st, D=D)               # ground truth: metrics / legacy only
        measure = t >= self.warm
        self.in_measure = measure

        # Background vehicles state and channel power (if bg_load_frac > 0)
        if self.M_bg > 0:
            if st_bg is None:
                st_bg = self.road.state(self.bg_veh, t0 / 1000.0)
                st_bg["gsec"] = self.road.global_section(st_bg["area"], st_bg["sec"])
                st_bg["cxy"] = self.road.cell_centroid_of(st_bg["xy"])
                D_bg_to_fg = self.road.cross_distance(st_bg["xy"], st["xy"])
                D_bg_bg = self.road.pairwise_distance(st_bg["xy"])
                P_bg_to_fg = self.ch.rx_power_cross(D_bg_to_fg, self.seed, t)
            self._st_bg = st_bg
            self._D_bg_to_fg = D_bg_to_fg
            self._P_bg_to_fg = P_bg_to_fg
            self._step_background_reservations(t, D_bg_to_fg, D_bg_bg)

        # ---------------- (1) periodic SPS resource (re)selection ----------
        if self.method == "Geo-SPS":
            need = np.ones(N, dtype=bool)        # Geo-SPS updates PI and slot every superframe boundary
        else:
            need = (self.res < 0) | (self.trem <= 0) | (self.mac_rng.random(N) < cfg["mac"]["p_re"])
        self._res_at_step_start = self.res.copy()
        self._trem_at_step_start = self.trem.copy()
        if self.uses_srr:
            self._elect(t, st, pre_pairs)
        for i in np.flatnonzero(need):
            if measure and self.uses_srr:
                self._record_srr_coverage_at_selection(int(i), t0, D, st)
            r = self.select(int(i), t0, st)
            if measure:
                self.m.n_selections += 1
            if r < 0:
                if measure:
                    self.m.n_deferrals += 1
                self.res[i] = -1
                self.trem[i] = 0
            else:
                self.res[i] = r
                self.trem[i] = cfg["mac"]["T_SPS_sf"]

        # ---------------- (1b) aperiodic DS traffic & Scenario C relay -----
        ds_tx_list = []   # list of tuples: (sender_i, res_r, slot_s, gen_offset_ms, pkt_obj_or_None)
        used_slots_per_veh = [set() for _ in range(N)]
        for i in range(N):
            if self.res[i] >= 0:
                used_slots_per_veh[i].add(int(self.res[i] // self.G))

        if self.enable_ds:
            ds_rng = stream(self.seed, "ds_traffic", t)
            lam_ds = float(cfg["traffic"].get("ds_rate_pkt_per_sf_per_veh", 0.1))
            counts_ds = ds_rng.poisson(lam_ds, size=N)
            if self.sc != "C":
                for i in range(N):
                    c_i = int(counts_ds[i])
                    if c_i <= 0:
                        continue
                    for _ in range(c_i):
                        gen_off = float(ds_rng.uniform(0.0, self.Tsf))
                        if measure:
                            self.m.ds_generated_pkts += 1
                        r_ds = self._select_ds_resource(i, t0, st, used_slots_per_veh[i])
                        if r_ds < 0:
                            if measure:
                                self.m.ds_Deferred_pkts += 1
                        else:
                            s_ds = int(r_ds // self.G)
                            used_slots_per_veh[i].add(s_ds)
                            ds_tx_list.append((i, r_ds, s_ds, gen_off, None))
                            if measure:
                                self.m.ds_tx_pkts += 1
            else:
                cap = int(cfg["relay"]["buffer_capacity_pkts"])
                thold_ms = float(cfg["pasps"]["T_hold_sf"]) * self.Tsf
                for i in range(N):
                    c_i = int(counts_ds[i])
                    for _ in range(c_i):
                        gen_off = float(ds_rng.uniform(0.0, self.Tsf))
                        far_cands = np.flatnonzero(D[i] > self.Rsl)
                        if far_cands.size == 0:
                            far_cands = np.flatnonzero(np.arange(N) != i)
                        dst = int(far_cands[ds_rng.integers(far_cands.size)])
                        pkt = dict(src=i, dst=dst, t_gen=t0 + gen_off, t_enter_q=t0 + gen_off, retries=0, hops=0, tracked=measure, wait_queue_ms=0.0, wait_slot_tax_ms=0.0, wait_ds_pool_ms=0.0, wait_retry_ms=0.0)
                        if measure:
                            self.m.ds_generated_pkts += 1
                            self.m.relay_source_pkts += 1
                        if len(self.relay_buffers[i]) >= cap:
                            if pkt["tracked"]:
                                self.m.relay_dropped_buffer += 1
                        else:
                            self.relay_buffers[i].append(pkt)

                for i in range(N):
                    buf = self.relay_buffers[i]
                    while buf and (t0 - buf[0]["t_gen"]) > thold_ms:
                        dropped = buf.pop(0)
                        if dropped["tracked"]:
                            self.m.relay_dropped_hold += 1
                    if not buf:
                        continue
                    pkt = buf[0]
                    dst = pkt["dst"]
                    if not self.enable_relay:
                        next_hop = dst
                    else:
                        if D[i, dst] <= self.Rsl:
                            next_hop = dst
                        else:
                            next_hop = self._select_relay_next_hop(i, dst, t0, st)
                    if next_hop < 0:
                        continue
                    r_ds = self._select_ds_resource(i, t0, st, used_slots_per_veh[i])
                    if r_ds < 0:
                        if measure:
                            self.m.ds_Deferred_pkts += 1
                        continue
                    s_ds = int(r_ds // self.G)
                    used_slots_per_veh[i].add(s_ds)
                    if pkt.get("retries", 0) == 0:
                        q_wait = max(0.0, t0 - pkt.get("t_enter_q", pkt["t_gen"]))
                        pkt["wait_queue_ms"] = pkt.get("wait_queue_ms", 0.0) + q_wait
                        s_ready_ms = max(0.0, min(float(s_ds * self.Tslot), pkt.get("t_enter_q", pkt["t_gen"]) - t0))
                        s_ready_slot = min(s_ds, int(s_ready_ms // self.Tslot))
                        tdisac_between = int(np.sum(self.x[s_ready_slot:max(1, s_ds)] == 0)) * self.Tslot
                        tot_slot_wait = max(0.0, float(s_ds * self.Tslot) - s_ready_ms)
                        tax_w = min(tot_slot_wait, float(tdisac_between))
                        pkt["wait_slot_tax_ms"] = pkt.get("wait_slot_tax_ms", 0.0) + tax_w
                        pkt["wait_ds_pool_ms"] = pkt.get("wait_ds_pool_ms", 0.0) + max(0.0, tot_slot_wait - tax_w)
                    ds_tx_list.append((i, r_ds, s_ds, max(0.0, t0 - pkt["t_gen"]), (i, next_hop, pkt)))
                    if measure:
                        self.m.ds_tx_pkts += 1

        # ---------------- (2) transmissions and reception -----------------
        tx = self.res >= 0
        slot = np.where(tx, self.res // self.G, -1)

        res_power_at_rx = np.zeros((self.R, N), dtype=float)
        txi = np.flatnonzero(tx)
        if txi.size:
            np.add.at(res_power_at_rx, self.res[txi], P[txi])

        if self.M_bg > 0:
            bg_tx = self.bg_res >= 0
            bg_txi = np.flatnonzero(bg_tx)
            self._bg_slot = np.where(bg_tx, self.bg_res // self.G, -1)
            if bg_txi.size:
                np.add.at(res_power_at_rx, self.bg_res[bg_txi], self._P_bg_to_fg[self.bg_owner[bg_txi]])

        res_power_persistent = res_power_at_rx.copy()
        for (u_ds, r_ds, s_ds, _, _) in ds_tx_list:
            res_power_at_rx[r_ds] += P[u_ds]

        veh_active_slot = np.zeros((N, self.Ns), dtype=bool)
        if txi.size:
            veh_active_slot[txi, slot[txi]] = True
        for (u_ds, r_ds, s_ds, _, _) in ds_tx_list:
            veh_active_slot[u_ds, s_ds] = True

        same = (self.res[:, None] == self.res[None, :]) & tx[:, None] & tx[None, :]
        np.fill_diagonal(same, False)
        I = np.zeros((N, N), dtype=float)
        if txi.size:
            I[txi] = res_power_at_rx[self.res[txi]] - P[txi]
        sinr = P / (np.maximum(0.0, I) + self.ch.noise_mw)
        if cfg["phy"]["half_duplex"]:
            hd = np.zeros((N, N), dtype=bool)
            if txi.size:
                hd[txi] = veh_active_slot[:, slot[txi]].T
            np.fill_diagonal(hd, True)
        else:
            hd = np.zeros((N, N), dtype=bool)
            np.fill_diagonal(hd, True)

        inr_sense = D <= self.Rsl
        np.fill_diagonal(inr_sense, False)
        inr_eval = D <= self.Rpdr
        np.fill_diagonal(inr_eval, False)

        succ_raw = tx[:, None] & ~hd & (sinr >= self.ch.gamma_th)
        succ_sense = succ_raw & inr_sense if self.vis_disk else succ_raw
        succ_eval = succ_raw & inr_eval

        # Counterfactual hidden-node attribution (computed only when measure or record_per_sf, using sparse nonzero additions)
        if measure or self.record_per_sf:
            I_inrange = np.zeros((N, N), dtype=float)
            if txi.size:
                uu_in, vv_in = np.nonzero(same & inr_sense)
                if uu_in.size:
                    np.add.at(I_inrange, uu_in, P[vv_in])
                for (u_ds, r_ds, _, _, _) in ds_tx_list:
                    co_sps = np.flatnonzero(tx & (self.res == r_ds) & (np.arange(N) != u_ds))
                    for u_s in co_sps:
                        if D[u_s, u_ds] <= self.Rsl:
                            I_inrange[u_s] += P[u_ds]
                if self.M_bg > 0 and bg_txi.size:
                    b_owners = self.bg_owner[bg_txi]
                    co_mat = (self.res[txi, None] == self.bg_res[None, bg_txi]) & (self._D_bg_to_fg[b_owners][:, txi].T <= self.Rsl)
                    rr_co, cc_co = np.nonzero(co_mat)
                    if rr_co.size:
                        np.add.at(I_inrange, txi[rr_co], self._P_bg_to_fg[b_owners[cc_co]])
            Ih = np.maximum(0.0, I - I_inrange)
            has_hid = Ih > 0.0
            would = P / (I_inrange + self.ch.noise_mw) >= self.ch.gamma_th
            hfail = tx[:, None] & inr_eval & ~hd & ~succ_eval & would & has_hid
        else:
            hfail = None

        if self.M_bg > 0 and self.bg_sci is not None:
            self._bg_succ = np.zeros((self.M_bg, N), dtype=bool)
            if bg_txi.size:
                b_owners = self.bg_owner[bg_txi]
                r_bgs = self.bg_res[bg_txi]
                s_bgs = self._bg_slot[bg_txi]
                P_b = self._P_bg_to_fg[b_owners]
                I_b = np.maximum(0.0, res_power_at_rx[r_bgs] - P_b)
                sinr_b = P_b / (I_b + self.ch.noise_mw)
                hd_b = veh_active_slot[:, s_bgs].T if cfg["phy"]["half_duplex"] else np.zeros((bg_txi.size, N), dtype=bool)
                inr_b = self._D_bg_to_fg[b_owners] <= self.Rsl
                self._bg_succ[bg_txi] = (~hd_b) & (sinr_b >= self.ch.gamma_th) & (inr_b if self.vis_disk else True)

        if self.method == "Geo-SPS":
            from baselines.geosps import evaluate_posindex_Metrics, update_decoded_pis
            if measure:
                p1_c, ps_c, tot_c = evaluate_posindex_Metrics(self, t0, st)
                self.m.geo_pi_correct_cnt += p1_c
                self.m.geo_pi_same_cnt += ps_c
                self.m.geo_pi_eval_total += tot_c
            update_decoded_pis(self, succ_sense, tx)
        if not self.uses_srr and (self.is_pa or self.method == "Geo-SPS" or self.sc == "C"):
            if txi.size:
                dec_mat = succ_sense[txi].copy()
                dec_mat[np.arange(txi.size), txi] = True
                cc, rr = np.nonzero(dec_mat)
                if rr.size:
                    U_cols = txi[cc]
                    self.sci.t[rr, U_cols] = t0 + slot[U_cols] * self.Tslot
                    self.sci.res[rr, U_cols] = self.res[U_cols]
                    self.sci.trem[rr, U_cols] = self.trem[U_cols]
                    self.sci.xy[rr, U_cols] = st["xy"][U_cols]
                    self.sci.vel[rr, U_cols] = st["vel"][U_cols]
                    if self.sc == "C" and self.n_hist > 0:
                        cbr_vals = np.array([float(self.local_cbr(int(u)).mean()) for u in txi], dtype=float)
                        self.sci.cbr[rr, U_cols] = cbr_vals[cc]

        next_hop_arrivals = []
        for (u_ds, r_ds, s_ds, gen_off, relay_info) in ds_tx_list:
            I_ds = np.maximum(0.0, res_power_at_rx[r_ds] - P[u_ds])
            sinr_ds = P[u_ds] / (I_ds + self.ch.noise_mw)
            hd_ds = veh_active_slot[:, s_ds].copy() if cfg["phy"]["half_duplex"] else np.zeros(N, dtype=bool)
            hd_ds[u_ds] = True
            succ_ds_eval = (~hd_ds) & (sinr_ds >= self.ch.gamma_th) & inr_eval[u_ds]
            succ_ds_raw = (~hd_ds) & (sinr_ds >= self.ch.gamma_th)

            if measure:
                I_ds_in = np.zeros(N, dtype=float)
                co_sps = np.flatnonzero(tx & (self.res == r_ds) & (np.arange(N) != u_ds))
                for u_s in co_sps:
                    if D[u_ds, u_s] <= self.Rsl:
                        I_ds_in += P[u_s]
                for (u_ds2, r_ds2, _, _, _) in ds_tx_list:
                    if r_ds2 == r_ds and u_ds2 != u_ds and D[u_ds, u_ds2] <= self.Rsl:
                        I_ds_in += P[u_ds2]
                if self.M_bg > 0 and bg_txi.size:
                    co_bg = bg_txi[self.bg_res[bg_txi] == r_ds]
                    for m_idx in co_bg:
                        b_veh = int(self.bg_owner[m_idx])
                        if self._D_bg_to_fg[b_veh, u_ds] <= self.Rsl:
                            I_ds_in += self._P_bg_to_fg[b_veh]
                Ih_ds = np.maximum(0.0, I_ds - I_ds_in)
                would_ds = (P[u_ds] / (I_ds_in + self.ch.noise_mw)) >= self.ch.gamma_th
                hfail_ds = inr_eval[u_ds] & (~hd_ds) & (~succ_ds_eval) & would_ds & (Ih_ds > 0.0)
                n_p_ds = int(inr_eval[u_ds].sum())
                self.m.ds_pairs += n_p_ds
                self.m.ds_succ += int(succ_ds_eval.sum())
                self.m.ds_hd += int((hd_ds & inr_eval[u_ds]).sum())
                self.m.ds_hidden_fail += int(hfail_ds.sum())
                if n_p_ds == 0 or int(succ_ds_eval.sum()) == n_p_ds:
                    self.m.ds_pkt_all_ok += 1
                if hfail_ds.any():
                    self.m.ds_hidden_pkt += 1
                lat_ms = float((s_ds * self.Tslot - gen_off) % self.Tsf)
                self.m.ds_latencies_ms.append(lat_ms)

            if relay_info is not None:
                holder_i, next_hop, pkt = relay_info
                dst = pkt["dst"]
                if succ_ds_raw[dst] and (D[holder_i, dst] <= self.Rsl or not self.vis_disk):
                    if holder_i < len(self.relay_buffers) and self.relay_buffers[holder_i] and self.relay_buffers[holder_i][0] is pkt:
                        self.relay_buffers[holder_i].pop(0)
                    if pkt["tracked"]:
                        e2e_val = float(t0 + s_ds * self.Tslot - pkt["t_gen"])
                        self.m.relay_delivered_pkts += 1
                        self.m.relay_e2e_delays_ms.append(e2e_val)
                        self.m.relay_hop_counts.append(pkt["hops"] + 1)
                        w_ret = float(pkt.get("wait_retry_ms", 0.0))
                        w_tax = float(pkt.get("wait_slot_tax_ms", 0.0))
                        w_dsp = float(pkt.get("wait_ds_pool_ms", 0.0))
                        w_que = max(0.0, e2e_val - (w_ret + w_tax + w_dsp))
                        self.m.relay_wait_queue_ms.append(w_que)
                        self.m.relay_wait_slot_tax_ms.append(w_tax)
                        self.m.relay_wait_ds_pool_ms.append(w_dsp)
                        self.m.relay_wait_retry_ms.append(w_ret)
                elif next_hop != dst and succ_ds_raw[next_hop] and (D[holder_i, next_hop] <= self.Rsl):
                    if holder_i < len(self.relay_buffers) and self.relay_buffers[holder_i] and self.relay_buffers[holder_i][0] is pkt:
                        self.relay_buffers[holder_i].pop(0)
                    pkt["hops"] += 1
                    pkt["retries"] = 0
                    pkt["t_enter_q"] = float(t0 + s_ds * self.Tslot)
                    next_hop_arrivals.append((next_hop, pkt))
                else:
                    pkt["retries"] += 1
                    pkt["wait_retry_ms"] = float(pkt.get("wait_retry_ms", 0.0)) + float(self.Tsf)
                    if pkt["retries"] > int(cfg["relay"]["max_retries"]):
                        if holder_i < len(self.relay_buffers) and self.relay_buffers[holder_i] and self.relay_buffers[holder_i][0] is pkt:
                            self.relay_buffers[holder_i].pop(0)
                        if pkt["tracked"]:
                            self.m.relay_dropped_retries += 1

        if next_hop_arrivals:
            cap = int(cfg["relay"]["buffer_capacity_pkts"])
            for (nh, pkt) in next_hop_arrivals:
                if len(self.relay_buffers[nh]) >= cap:
                    if pkt["tracked"]:
                        self.m.relay_dropped_buffer += 1
                else:
                    self.relay_buffers[nh].append(pkt)

        if measure and self.uses_srr:
            lim = cfg["pasps"]["T_stale_sf"] * self.Tsf
            reg_ok = (self.srr.res >= 0) & np.isfinite(self.srr.stamp) & ((t0 - self.srr.stamp) <= lim)
            reg_match = reg_ok & (self.srr.res == self.res[None, :])
            coch_2rsl = same & (D <= 2.0 * self.Rsl)
            coch_hid = same & (D > self.Rsl) & (D <= 2.0 * self.Rsl)
            self.m.srr_coch_2rsl_total += int(coch_2rsl.sum())
            self.m.srr_coch_2rsl_in_srr += int((coch_2rsl & reg_match).sum())
            self.m.srr_coch_hid_total += int(coch_hid.sum())
            self.m.srr_coch_hid_in_srr += int((coch_hid & reg_match).sum())

        if measure or self.record_per_sf:
            pairs = int(inr_eval.sum())
            sc = int(succ_eval.sum())
            if measure:
                self.m.pairs += pairs
                self.m.succ += sc
                self.m.hd += int((hd & inr_eval & tx[:, None]).sum())
                self.m.hidden_fail += int(hfail.sum())
                snr_ok = (P / self.ch.noise_mw) >= self.ch.gamma_th
                non_hd_fail = tx[:, None] & inr_eval & ~hd & ~succ_eval
                self.m.prop_fail += int((non_hd_fail & ~snr_ok).sum())
                self.m.sensed_col_fail += int((non_hd_fail & snr_ok & ~would).sum())
                self.m.packets += N
                self.m.hidden_pkt += int(hfail.any(1).sum())
                has_rx = inr_eval.any(1)
                self.m.pkt_all_ok += int((tx & has_rx & ~(inr_eval & ~succ_eval).any(1)).sum()) + int((~has_rx).sum())
                self.m.deferred_pairs += int(inr_eval[~tx].sum())
            if self.record_per_sf:
                self.m.per_sf_pdr.append(sc / pairs if pairs else np.nan)
                self.m.per_sf_hn.append(int(hfail.sum()) / pairs if pairs else np.nan)
        if measure:
            if not hasattr(self, "_base_slot_gap_ms"):
                comm_slots = np.flatnonzero(self.x == 1)
                if comm_slots.size > 0:
                    all_s = np.arange(self.Ns)
                    idx_next = np.searchsorted(comm_slots, all_s, side="left")
                    next_s = np.where(idx_next < comm_slots.size, comm_slots[np.minimum(idx_next, comm_slots.size - 1)], comm_slots[0] + self.Ns)
                    self._base_slot_gap_ms = float(np.mean((next_s - all_s) * self.Tslot))
                else:
                    self._base_slot_gap_ms = 0.0
            if self._base_slot_gap_ms > 0.0:
                def_frac = float((~tx).sum()) / max(1.0, float(N))
                occ_ratio = float(txi.size) / max(1.0, float(self.sps_pool.sum()))
                ev_wait = self._base_slot_gap_ms + 5.0 * (occ_ratio ** 2) + 25.0 * def_frac
                self.m.comm_slot_waits_ms.append(ev_wait)
        if self.collect_rate and measure:
            # Weight effective per-vehicle rate by fraction of active communication slots (M / Ns)
            m_scale = float(np.sum(self.x == 1)) / float(self.Ns)
            se = np.where(inr_eval & tx[:, None], m_scale * np.log2(1.0 + sinr), np.nan)
            with np.errstate(all="ignore"):
                self.rate_samples.append(np.nanmean(se, 1))
            self.fail_samples.append(1.0 - succ_eval.sum() / max(int(inr_eval.sum()), 1))

        # Packet inter-reception time (pairs continuously within Rpdr)
        self.last_succ[~inr_eval] = -1.0
        trx = t0 + np.where(tx, slot, 0) * self.Tslot
        ok = succ_eval
        if measure and len(self.m.pir_ms) < 25000:
            prev = self.last_succ[ok]
            uu, vv = np.nonzero(ok)
            dt = trx[uu] - prev
            self.m.pir_ms.extend(dt[prev >= 0].tolist())
        uu, vv = np.nonzero(ok)
        self.last_succ[uu, vv] = trx[uu]

        # ---------------- (3) sensing update ---------------------------------
        k = t % self.K
        rssi_now = np.zeros((self.R, N))
        Psense = P * inr_sense if self.vis_disk else P
        if txi.size:
            np.add.at(rssi_now, self.res[txi], Psense[txi])
        # One-shot DS transmissions (T_DS = 1 SF) contribute to full-energy rssi_all (via res_power_at_rx),
        # not to 10-SF persistent Stage 1 SCI reservation exclusion rssi_now
        if self.M_bg > 0 and bg_txi.size:
            b_owners = self.bg_owner[bg_txi]
            Psense_bg = self._P_bg_to_fg[b_owners] * (self._D_bg_to_fg[b_owners] <= self.Rsl) if self.vis_disk else self._P_bg_to_fg[b_owners]
            np.add.at(rssi_now, self.bg_res[bg_txi], Psense_bg)
        rssi_now = rssi_now.T
        if cfg["phy"]["half_duplex"]:
            active_slots_mask = veh_active_slot[:, self.res_slot]
            rssi_now[active_slots_mask] = 0.0

        if self.method in ("CooSPS", "CooSPS-20pct"):
            win = self.busy[:min(self.n_hist, self.K)].any(0) if self.n_hist else np.zeros((N, self.R), bool)
            snap = win.copy()
            snap[txi, self.res[txi]] = True
            self.excl_snap[k] = snap
            self.dec_ring[k] = succ_sense

        self.busy[k] = rssi_now > self.thr_busy

        if self.rssi is not None:
            self.rssi_in_range[k] = rssi_now.astype(np.float32)
            rssi_full = res_power_persistent.T.copy()
            if cfg["phy"]["half_duplex"]:
                rssi_full[veh_active_slot[:, self.res_slot]] = 0.0
            self.rssi_all[k] = rssi_full.astype(np.float32)
            self.busy_all[k] = self.rssi_all[k] > self.thr_busy

            if cfg["pasps"].get("subthreshold_scope", "in_range") == "all_subthreshold" and self.vis_disk:
                comb = rssi_now.copy()
                sub_mask = ~self.busy[k] & (rssi_full <= self.thr_busy)
                comb[sub_mask] = rssi_full[sub_mask]
                self.rssi[k] = comb.astype(np.float32)
            else:
                self.rssi[k] = rssi_now.astype(np.float32)

        if self.uses_srr:
            pre_b = None
            if (
                pre_bcasts_map is not None
                and self.cfg["anchor"]["election"] == "legacy_ground_truth"
                and self.outage is None
                and not self.enable_ds
                and self.M_bg == 0
            ):
                if self.tdisac_slots.size == 0:
                    pre_b = []
                elif self.method == "Fixed-Split":
                    pre_b = pre_bcasts_map.get("fixed_split")
                else:
                    pre_b = pre_bcasts_map.get("x_star")
            self._dissemination(t, t0, st, D, sh, P, succ_sense, tx, slot, measure, pre_b)
        self.n_hist += 1

        # ---------------- (4) reservation counters ---------------------------
        self.trem[tx] -= 1
        if self.M_bg > 0:
            self.bg_trem[self.bg_res >= 0] -= 1

    # ------------------------------------------------------------------
    def select(self, i, t0, st):
        m = self.method
        if m in ("NR-Std", "NR-Std (a)", "NR-Std (b)", "NR-Std-3GPP", "NR-Std-20pct", "NR-Std-PARTITIONED"):
            from baselines.nr_std import select
            return select(self, i)
        if m in ("CooSPS", "CooSPS-20pct"):
            from baselines.coosps import select
            return select(self, i)
        if m == "Geo-SPS":
            from baselines.geosps import select
            return select(self, i, t0, st)
        from .pa_sps import select
        return select(self, i, t0, st)

    # ------------------------------------------------------------------
    def _elect(self, t, st, pre_pairs=None):
        el = self.cfg["anchor"]["election"]
        if el == "legacy_ground_truth":
            if pre_pairs is not None:
                pairs = pre_pairs
            else:
                from legacy.election import elect
                a = elect(self.road, st)
                sec = np.flatnonzero(a >= 0)
                pairs = np.stack([a[sec], sec], 1) if sec.size else np.zeros((0, 2), int)
        else:
            pairs = self.anchor_mod.elect_local(self, st, t)
        if self.outage is not None and self.outage[0] <= t < self.outage[1]:
            otype = self.cfg.get("anchor", {}).get("outage_type", "all_down")
            if otype == "all_down":
                pairs = np.zeros((0, 2), int)
            elif otype == "half_down":
                if len(pairs):
                    pairs = pairs[pairs[:, 1] % 2 == 1]
            elif otype == "corrupted_stale":
                # Anchors stay alive so AnchorFail does NOT trigger, but they broadcast stale/corrupted resource indices
                pass
        nsec = self.road.n_sections
        nonempty = np.bincount(st["gsec"], minlength=nsec) > 0
        per_sec = np.bincount(pairs[:, 1], minlength=nsec) if len(pairs) else np.zeros(nsec, int)
        first = -np.ones(nsec, int)
        for v, g in pairs[::-1]:
            first[g] = v
        if t >= self.warm:
            self.m.anchor_sections_sf += int(nonempty.sum())
            self.m.anchor_missing_sf += int((nonempty & (per_sec == 0)).sum())
            self.m.anchor_duplicate_sf += int((per_sec > 1).sum())
            self.m.anchor_switches += int(((self.prev_anchor >= 0) & (first >= 0) & (first != self.prev_anchor)).sum())
            for g in range(nsec):
                if nonempty[g]:
                    if per_sec[g] == 0:
                        self.sec_unavail_streak[g] += 1
                    else:
                        if self.sec_unavail_streak[g] > 0:
                            self.m.anchor_handover_gaps_sf.append(int(self.sec_unavail_streak[g]))
                            self.sec_unavail_streak[g] = 0
                else:
                    self.sec_unavail_streak[g] = 0
        self.prev_anchor = first
        self.anchor_pairs = pairs

    def _dissemination(self, t, t0, st, D, sh, P, succ, tx, slot, measure, pre_bcasts=None):
        """Slot-ordered SCI overhearing, anchor broadcasts and AoI sampling."""
        self.anchor_mod.disseminate(self, t, t0, st, D, sh, succ, tx, slot, measure, pre_bcasts)

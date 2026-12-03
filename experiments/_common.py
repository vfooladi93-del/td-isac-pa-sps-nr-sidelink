"""Shared experiment helpers: exact frozen Table III overrides, CRN trace builder, metric extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import yaml

from sim.channel import Channel
from sim.common import load_config
from sim.engine import Simulation
from sim.road import make_road
from sim.superframe import pattern_from_tdisac

N_SF_DEFAULT = 300
WARMUP_DEFAULT = 100

FROZEN_PASPS_PARAMS = {'beta': 50.0,
 'cbr_mode': 'printed',
 'ds_k': 1.5,
 'fallback_scope': 'per_section',
 'gamma_per_m': 0.005,
 'include_bg_in_srr': False,
 'phi_mode': 'window_mean',
 'rho_mode': 'max',
 'schedule_mode': 'cyclic_fdma',
 'sensing_scope': 'energy_all',
 'srr_2hop_only': True,
 'srr_record_timestamp': 'source_sci',
 'w_cbr': 0.3,
 'w_occ': 0.1,
 'w_phy': 0.6}

ENV_SPECS = {'V0': {'G': 2,
        'bg_load_frac': 0.8,
        'bg_scale_with_N': True,
        'cluster_sigma_m': 90.0,
        'env_label': 'V0',
        'headway_mode': 'clustered',
        'n_clusters': 3,
        'pathloss_exponent': 2.0,
        'pdr_range_m': 600.0,
        'subchannels_per_cam': 10,
        'v_kmh': [90.0, 130.0]},
 'V1_bg040': {'G': 2,
              'bg_load_frac': 0.4,
              'bg_scale_with_N': True,
              'cluster_sigma_m': 90.0,
              'env_label': 'V1_bg040',
              'headway_mode': 'clustered',
              'n_clusters': 3,
              'pathloss_exponent': 2.0,
              'pdr_range_m': 600.0,
              'subchannels_per_cam': 10,
              'v_kmh': [90.0, 130.0]},
 'V1_bg060': {'G': 2,
              'bg_load_frac': 0.6,
              'bg_scale_with_N': True,
              'cluster_sigma_m': 90.0,
              'env_label': 'V1_bg060',
              'headway_mode': 'clustered',
              'n_clusters': 3,
              'pathloss_exponent': 2.0,
              'pdr_range_m': 600.0,
              'subchannels_per_cam': 10,
              'v_kmh': [90.0, 130.0]},
 'V2_G3_bg060': {'G': 3,
                 'bg_load_frac': 0.6,
                 'bg_scale_with_N': True,
                 'cluster_sigma_m': 90.0,
                 'env_label': 'V2_G3_bg060',
                 'headway_mode': 'clustered',
                 'n_clusters': 3,
                 'pathloss_exponent': 2.0,
                 'pdr_range_m': 600.0,
                 'subchannels_per_cam': 6,
                 'v_kmh': [90.0, 130.0]},
 'V2_G5_bg060': {'G': 5,
                 'bg_load_frac': 0.6,
                 'bg_scale_with_N': True,
                 'cluster_sigma_m': 90.0,
                 'env_label': 'V2_G5_bg060',
                 'headway_mode': 'clustered',
                 'n_clusters': 3,
                 'pathloss_exponent': 2.0,
                 'pdr_range_m': 600.0,
                 'subchannels_per_cam': 4,
                 'v_kmh': [90.0, 130.0]},
 'V3_140kmh_TR37885': {'G': 5,
                       'bg_load_frac': 0.6,
                       'bg_scale_with_N': True,
                       'cluster_sigma_m': 90.0,
                       'env_label': 'V3_140kmh_TR37885',
                       'headway_mode': 'exponential',
                       'n_clusters': 3,
                       'pathloss_exponent': 2.0,
                       'pdr_range_m': 600.0,
                       'subchannels_per_cam': 4,
                       'v_kmh': [140.0, 140.0]},
 'V3_70kmh_TR37885': {'G': 5,
                      'bg_load_frac': 0.6,
                      'bg_scale_with_N': True,
                      'cluster_sigma_m': 90.0,
                      'env_label': 'V3_70kmh_TR37885',
                      'headway_mode': 'exponential',
                      'n_clusters': 3,
                      'pathloss_exponent': 2.0,
                      'pdr_range_m': 600.0,
                      'subchannels_per_cam': 4,
                      'v_kmh': [70.0, 70.0]}}

METHODS_MAIN = [
    ("PA-SPS (Q=5)", "PA-SPS", 5),
    ("PA-SPS (Q=10)", "PA-SPS", 10),
    ("PA-SPS-nSRR (Q=5)", "PA-SPS-nSRR", 5),
    ("NR-Std", "NR-Std", 10),
    ("CooSPS (20%-floor)", "CooSPS-20pct", 10),
    ("CooSPS (no-floor)", "CooSPS", 10),
    ("Geo-SPS", "Geo-SPS", 10),
]

BASELINE_METHODS = [
    ("NR-Std", "NR-Std"),
    ("CooSPS (20%-floor)", "CooSPS-20pct"),
    ("CooSPS (no-floor)", "CooSPS"),
    ("Geo-SPS", "Geo-SPS"),
]


def parse_seeds(spec: str) -> list[int]:
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def load_env_profile(config_path: Path | None, env_name: str | None = None) -> tuple[str, dict[str, Any]]:
    if config_path is not None:
        raw = yaml.safe_load(config_path.read_text())
        env = str(raw.get("environment", env_name or "V2_G5_bg060"))
        return env, dict(ENV_SPECS[env])
    env = env_name or "V2_G5_bg060"
    return env, dict(ENV_SPECS[env])


def build_gate8_overrides(
    env_spec: Dict[str, Any],
    scenario: str = "B",
    q_val: int = 10,
    pool_mode: str = "unmatched_default",
    include_bg_in_srr: bool | None = None,
    ds_k: float | None = None,
) -> dict:
    p = FROZEN_PASPS_PARAMS
    ov = {
        "superframe": {"Q_tdisac": int(q_val)},
        "phy": {
            "subchannels_per_cam": int(env_spec["subchannels_per_cam"]),
            "bg_load_frac": float(env_spec["bg_load_frac"]),
            "bg_scale_with_N": bool(env_spec["bg_scale_with_N"]),
            "pathloss_exponent": float(env_spec["pathloss_exponent"]),
            "R_SL_m": 300.0,
            "pdr_range_m": float(env_spec["pdr_range_m"]),
        },
        "mac": {
            "enable_ds_in_B": (scenario == "B"),
            "enable_ds_in_C": True,
            "delta_DS_mode": "demand_sized",
            "delta_DS_k": float(ds_k if ds_k is not None else p["ds_k"]),
        },
        "scenarios": {
            "B": {
                "n_clusters": int(env_spec["n_clusters"]),
                "cluster_sigma_m": float(env_spec["cluster_sigma_m"]),
            }
        },
        "anchor": {
            "election": "local",
            "schedule_mode": p["schedule_mode"],
        },
        "pasps": {
            "srr_record_timestamp": p["srr_record_timestamp"],
            "sensing_scope": p["sensing_scope"],
            "cbr_mode": p["cbr_mode"],
            "phi_mode": p["phi_mode"],
            "rho_mode": p["rho_mode"],
            "beta": float(p["beta"]),
            "w_phy": float(p["w_phy"]),
            "w_cbr": float(p["w_cbr"]),
            "w_occ": float(p["w_occ"]),
            "gamma_per_m": float(p["gamma_per_m"]),
            "fallback_scope": p["fallback_scope"],
            "include_bg_in_srr": bool(p["include_bg_in_srr"] if include_bg_in_srr is None else include_bg_in_srr),
            "srr_2hop_only": bool(p["srr_2hop_only"]),
        },
    }
    if pool_mode != "unmatched_default":
        ov["mac"]["equal_pool_mode"] = pool_mode
    return ov



def make_overrides(env_name: str, q_val: int, pool_mode: str = "unmatched_default", extra: dict | None = None) -> dict:
    if pool_mode == "80_slots_1120":
        raise ValueError("Pool mode '80_slots_1120' is DEPRECATED. Use 'matched_budget_Q5' or 'matched_budget_Q10'.")
    es = ENV_SPECS[env_name]
    ov = build_gate8_overrides(es, scenario="B", q_val=q_val, pool_mode=pool_mode)
    ov["scenarios"]["B"]["v_kmh"] = list(es["v_kmh"])
    ov["scenarios"]["B"]["headway_mode"] = es["headway_mode"]
    if extra:
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(ov.get(k), dict):
                for sk, sv in v.items():
                    if isinstance(sv, dict) and isinstance(ov[k].get(sk), dict):
                        ov[k][sk].update(sv)
                    else:
                        ov[k][sk] = sv
            else:
                ov[k] = v
    return ov


def build_full_trace(cfg: dict, scenario: str, N: int, seed: int, n_sf: int):
    """Precompute foreground and background trajectory/channel states once per (N, seed) for CRN sharing."""
    road = make_road(cfg, scenario)
    ch = Channel(cfg)
    veh = road.init_vehicles(seed, N)
    tsf = cfg["superframe"]["T_SF_ms"]
    Ns = cfg["superframe"]["N_s"]
    G = max(1, cfg["phy"]["N_sub"] // cfg["phy"]["subchannels_per_cam"])
    R = Ns * G
    res_slot = np.arange(R) // G

    bg_frac = float(cfg["phy"].get("bg_load_frac", 0.0))
    if bg_frac > 0.0:
        bg_scale = bool(cfg["phy"].get("bg_scale_with_N", True))
        bg_n_ref = float(cfg["phy"].get("bg_N_ref", 60.0))
        eff_bg = bg_frac * (float(N) / bg_n_ref) if bg_scale else bg_frac
        eff_bg = float(np.clip(eff_bg, 0.0, 0.85))
        x_bg_ref = pattern_from_tdisac(cfg["superframe"]["x_star_tdisac_slots"], Ns)
        n_bg_ref = int((x_bg_ref[res_slot] == 1).sum())
        M_bg = int(round(eff_bg * max(1, n_bg_ref)))
        N_bg = min(M_bg, max(24, N))
        bg_veh = road.init_vehicles(seed + 777777, N_bg) if M_bg > 0 else None
    else:
        M_bg = 0
        bg_veh = None

    steps = []
    for t in range(n_sf):
        t_s = (t * tsf) / 1000.0
        st = road.state(veh, t_s)
        D = road.pairwise_distance(st["xy"])
        sh = ch.shadow_db(seed, t, N)
        P = ch.rx_power(D, sh, ch.fading(seed, "fade", t, N))
        st["gsec"] = road.global_section(st["area"], st["sec"])
        st["cxy"] = road.cell_centroid_of(st["xy"])
        if M_bg > 0 and bg_veh is not None:
            st_bg = road.state(bg_veh, t_s)
            st_bg["gsec"] = road.global_section(st_bg["area"], st_bg["sec"])
            st_bg["cxy"] = road.cell_centroid_of(st_bg["xy"])
            D_bg_to_fg = road.cross_distance(st_bg["xy"], st["xy"])
            D_bg_bg = road.pairwise_distance(st_bg["xy"])
            P_bg_to_fg = ch.rx_power_cross(D_bg_to_fg, seed, t)
            steps.append((st, D, sh, P, None, None, st_bg, D_bg_to_fg, D_bg_bg, P_bg_to_fg))
        else:
            steps.append((st, D, sh, P, None, None))
    return steps



build_trace = build_full_trace


def extract_metrics(m, sim) -> dict:
    pir = np.asarray(m.pir_ms, dtype=float)
    ds_lat = np.asarray(m.ds_latencies_ms, dtype=float)
    true_ages = np.asarray(m.srr_true_ages_ms, dtype=float)
    stamp_ages = np.asarray(m.srr_stamp_ages_ms, dtype=float)
    pbits = np.asarray(getattr(m, "payload_bits", []), dtype=float)
    cap_per_slot = sim.cfg["anchor"]["R_ISAC"] * sim.cfg["anchor"]["B_ISAC_bits"]

    return dict(
        sps_pool_units=int(sim.sps_pool.sum()),
        ds_pool_units=int(sim.ds_pool.sum()),
        effective_delta_DS=float(sim.effective_delta_DS),
        PDR_pair=m.succ / m.pairs if m.pairs else np.nan,
        HN_pair=m.hidden_fail / m.pairs if m.pairs else np.nan,
        PDR_pkt=m.pkt_all_ok / m.packets if m.packets else np.nan,
        HN_pkt=m.hidden_pkt / m.packets if m.packets else np.nan,
        HD_pair=m.hd / m.pairs if m.pairs else np.nan,
        PIR95_ms=float(np.percentile(pir, 95)) if pir.size else np.nan,
        DS_PDR_pair=m.ds_succ / m.ds_pairs if m.ds_pairs else np.nan,
        DS_HN_pair=m.ds_hidden_fail / m.ds_pairs if m.ds_pairs else np.nan,
        DS_PDR_pkt=m.ds_pkt_all_ok / m.ds_tx_pkts if m.ds_tx_pkts else np.nan,
        DS_latency_ms=float(ds_lat.mean()) if ds_lat.size else np.nan,
        phi_cand_std=m.phi_cand_std_sum / m.diag_selections if m.diag_selections else np.nan,
        phi_cand_max=m.phi_cand_max_sum / m.diag_selections if m.diag_selections else np.nan,
        cbr_cand_mean=m.cbr_cand_mean_sum / m.diag_selections if m.diag_selections else np.nan,
        cbr_cand_nz_frac=m.cbr_cand_nz_frac_sum / m.diag_selections if m.diag_selections else np.nan,
        rho_cand_max=m.rho_cand_max_sum / m.srr_selections if m.srr_selections else np.nan,
        rho_cand_nz_frac=m.rho_cand_nz_frac_sum / m.srr_selections if m.srr_selections else np.nan,
        srr_cov_2rsl_all=m.srr_2rsl_known_all / m.srr_2rsl_total if m.srr_2rsl_total else np.nan,
        srr_cov_hidden_any=m.srr_hid_in_srr_any / m.srr_hid_total if m.srr_hid_total else np.nan,
        srr_cov_hidden_exact=m.srr_hid_in_srr_exact / m.srr_hid_total if m.srr_hid_total else np.nan,
        srr_cov_coch_hidden=m.srr_coch_hid_in_srr / m.srr_coch_hid_total if m.srr_coch_hid_total else np.nan,
        srr_true_age_mean_ms=float(true_ages.mean()) if true_ages.size else np.nan,
        srr_true_age_p95_ms=float(np.percentile(true_ages, 95)) if true_ages.size else np.nan,
        srr_stamp_age_mean_ms=float(stamp_ages.mean()) if stamp_ages.size else np.nan,
        fallback_frac=m.fallback_selections / max(m.fallback_selections + m.srr_selections, 1) if sim.is_pa else np.nan,
        payload_bits_mean=float(pbits.mean()) if pbits.size else np.nan,
        Q_bcast_mean=float(np.ceil(pbits / cap_per_slot).mean()) if pbits.size else np.nan,
    )


def extract_g4_metrics(m, sim) -> dict:
    base = extract_metrics(m, sim)
    srr_sel = max(1, m.srr_selections)
    dec_elig_2rsl = max(1, m.anchor_rx_elig_2rsl)
    dec_elig_1rsl = max(1, m.anchor_rx_elig_1rsl)
    comm_waits = np.asarray(m.comm_slot_waits_ms, dtype=float)
    pe_arr = np.asarray(m.sensing_pe_samples, dtype=float)
    rate_arr = np.asarray(sim.rate_samples, dtype=float) if sim.rate_samples else np.array([], dtype=float)

    rel_del = np.asarray(m.relay_e2e_delays_ms, dtype=float)
    rel_hops = np.asarray(m.relay_hop_counts, dtype=float)
    pos_raw = np.asarray(m.srr_pos_err_static_m, dtype=float)
    pos_ext = np.asarray(m.srr_pos_err_extrap_m, dtype=float)
    base.update({
        "anchor_decode_ratio_1rsl": m.anchor_rx_dec_1rsl / dec_elig_1rsl if m.anchor_rx_elig_1rsl else np.nan,
        "anchor_decode_ratio_2rsl": m.anchor_rx_dec_2rsl / dec_elig_2rsl if m.anchor_rx_elig_2rsl else np.nan,
        "rho_changed_top1_frac": m.rho_changed_top1_cnt / srr_sel if m.srr_selections else np.nan,
        "rho_changed_draw_frac": m.rho_changed_draw_cnt / srr_sel if m.srr_selections else np.nan,
        "comm_wait_event_ms": float(comm_waits.mean()) if comm_waits.size else np.nan,
        "sensing_pe_event": float(pe_arr.mean()) if pe_arr.size else np.nan,
        "rate_se_event": float(np.nanmean(rate_arr)) if rate_arr.size else np.nan,
        "relay_delivery_ratio": m.relay_delivered_pkts / m.relay_source_pkts if m.relay_source_pkts else np.nan,
        "relay_e2e_delay_mean_ms": float(rel_del.mean()) if rel_del.size else np.nan,
        "relay_e2e_delay_p95_ms": float(np.percentile(rel_del, 95)) if rel_del.size else np.nan,
        "relay_hops_mean": float(rel_hops.mean()) if rel_hops.size else np.nan,
        "srr_pos_err_raw_mean_m": float(pos_raw.mean()) if pos_raw.size else np.nan,
        "srr_pos_err_extrap_mean_m": float(pos_ext.mean()) if pos_ext.size else np.nan,
        "srr_cell_flip_frac": m.srr_cell_mismatch_static_cnt / m.srr_cell_eval_cnt if m.srr_cell_eval_cnt else np.nan,
        "posindex_correct_frac": m.geo_pi_correct_cnt / m.geo_pi_eval_total if getattr(m, "geo_pi_eval_total", 0) > 0 else np.nan,
        "same_posindex_col_frac": m.geo_pi_same_cnt / m.geo_pi_eval_total if getattr(m, "geo_pi_eval_total", 0) > 0 else np.nan,
        "hd_loss_rate": m.hd / max(1, m.pairs),
        "prop_loss_rate": getattr(m, "prop_fail", 0) / max(1, m.pairs),
        "sensed_col_loss_rate": getattr(m, "sensed_col_fail", 0) / max(1, m.pairs),
        "defer_loss_rate": m.deferred_pairs / max(1, m.pairs),
    })
    return base



def run_one(cfg: dict, scenario: str, N: int, seed: int, method_code: str, trace=None, n_sf: int = N_SF_DEFAULT, warmup: int = WARMUP_DEFAULT) -> dict[str, float]:
    sim = Simulation(cfg, scenario, N, seed, method_code, n_sf=n_sf, warmup=warmup)
    if sim.rssi is None:
        sim.rssi = np.zeros((sim.K, N, sim.R), np.float32)
        sim.rssi_in_range = np.zeros((sim.K, N, sim.R), np.float32)
        sim.rssi_all = np.zeros((sim.K, N, sim.R), np.float32)
        sim.busy_all = np.zeros((sim.K, N, sim.R), bool)
    m = sim.run(trace=trace)
    s = extract_g4_metrics(m, sim)
    if m.diag_selections > 0:
        cbr = float(m.cbr_cand_mean_sum / m.diag_selections)
    else:
        n_h = min(sim.n_hist, sim.K)
        cbr = float(sim.busy_all[:n_h].mean()) if (sim.busy_all is not None and n_h > 0) else float("nan")
    return {"pdr_pair": float(s["PDR_pair"]), "hn_pair": float(s["HN_pair"]), "pir95_ms": float(s["PIR95_ms"]), "cbr_mean": cbr}

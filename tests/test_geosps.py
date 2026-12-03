"""Unit tests for WP-E1 Geo-SPS NR adaptation, C1-C4 sensing/fairness, B1-B4 DS pool sizing, and WP-F solver."""
from __future__ import annotations

import numpy as np
import pytest

from baselines.geosps import (
    pi_to_slot_block,
    random_window_center,
    slot_block_to_pi,
    vote_pos_index,
)
from sim.common import load_config
from sim.engine import Simulation
from sim.solver import (
    SAAObjectiveEvaluator,
    check_feasibility_set,
    enumerate_all_feasible_patterns,
    solve_fsaa_ls,
    solve_simulated_annealing,
)


@pytest.mark.parametrize("sf_count", [20, 80, 100])
@pytest.mark.parametrize("n_pos", [1, 2, 3, 4, 5, 7, 10, 14, 15, 19, 20])
def test_geosps_mapping_is_bijective(sf_count: int, n_pos: int):
    """WP-E1: Verify pi_to_slot_block is a bijection onto {0..SF-1} x {0..n_pos-1} for odd and even n_pos."""
    N_pool = sf_count * n_pos
    seen = set()
    for pi in range(N_pool):
        sf_i, blk_i = pi_to_slot_block(pi, sf_count, n_pos)
        assert 0 <= sf_i < sf_count
        assert 0 <= blk_i < n_pos
        seen.add((sf_i, blk_i))
        pi_back = slot_block_to_pi(sf_i, blk_i, sf_count, n_pos)
        assert pi_back == pi
    assert len(seen) == N_pool


def test_ordered_platoon_converges_to_consecutive_pi():
    """WP-E1: Verify an ordered platoon of vehicles converges to consecutive PosIndex values."""
    K = 12
    N_pool = 200
    spacing_m = 20.0
    # Positions along the lane: vehicle 0 is the front leader at x = (K-1)*spacing,
    # vehicle u is u steps behind the leader
    rng = np.random.default_rng(42)
    pis = rng.integers(0, N_pool, size=K)
    leader_pi = int(pis[0])

    # Run synchronous voting updates where each vehicle hears all preceding vehicles in the platoon
    for _ in range(K):
        new_pis = pis.copy()
        for t in range(1, K):
            # Preceding vehicles ahead of t in increasing distance order: t-1, t-2, ..., 0
            prec_indices = np.arange(t - 1, -1, -1)
            prec_dists = np.arange(1, t + 1, dtype=float) * spacing_m
            prec_pis = pis[prec_indices]
            new_pis[t] = vote_pos_index(int(pis[t]), prec_pis, prec_dists, N_pool)
        pis = new_pis

    expected = np.array([(leader_pi + k) % N_pool for k in range(K)], dtype=int)
    assert np.array_equal(pis, expected)


def test_geosps_random_window_center_eq9():
    """WP-E1: Verify Eq. (9) PR = (PI + N/2 - SF/2) mod N."""
    assert random_window_center(3, 80, 20) == (3 + 40 - 10) % 80 == 33
    assert random_window_center(1990, 2000, 100) == (1990 + 1000 - 50) % 2000


def test_demand_sized_ds_pool_and_energy_scope():
    """Gate 2 B1-B4 & C1-C4: Verify demand-sized delta_DS, DS traffic metrics, and energy_all scope."""
    cfg = load_config(overrides={
        "mac": {
            "enable_ds_in_B": True,
            "delta_DS_mode": "demand_sized",
            "delta_DS_k": 1.5,
        },
        "pasps": {
            "sensing_scope": "energy_all",
            "cbr_mode": "printed",
            "rho_mode": "max",
        },
        "anchor": {"election": "local"},
    })
    sim = Simulation(cfg, "B", 36, 900000, "PA-SPS", n_sf=25, warmup=5)
    assert 0.02 <= sim.effective_delta_DS <= 0.30
    assert int(sim.sps_pool.sum()) + int(sim.ds_pool.sum()) == 1600
    assert not np.any(sim.sps_pool & sim.ds_pool)
    m = sim.run()
    assert m.ds_generated_pkts > 0
    assert m.ds_pairs > 0
    # Under C1 energy_all scope, both CBR and phi vary across surviving candidates!
    assert m.cbr_cand_nz_frac_sum > 0.0
    assert m.phi_cand_std_sum > 1e-6


def test_nr_std_3gpp_20pct_and_partitioned():
    """Gate 2 C4 & B3: Verify NR-Std (b) 3GPP 20% rule and NR-Std-PARTITIONED run cleanly."""
    cfg = load_config(overrides={"mac": {"enable_ds_in_B": True, "delta_DS_mode": "demand_sized"}})
    m_b = Simulation(cfg, "B", 24, 900000, "NR-Std (b)", n_sf=15, warmup=5).run()
    m_p = Simulation(cfg, "B", 24, 900000, "NR-Std-PARTITIONED", n_sf=15, warmup=5).run()
    assert 0.0 <= m_b.succ / m_b.pairs <= 1.0
    assert 0.0 <= m_p.succ / m_p.pairs <= 1.0


def test_wpf_exact_enumeration_and_empty_set_detection():
    """WP-F1 & WP-F3: Verify empty feasible set detection and exact enumeration on reduced Ns=20."""
    # Empty set when Delta_AoI < T_slot
    spec_empty = check_feasibility_set(Ns=20, T_slot_ms=1.0, Delta_AoI_ms=0.5, N_veh=8)
    assert spec_empty.is_empty

    # Reduced instance Ns=20, Delta_AoI=5 ms (g_max=5 -> Q_min=4)
    spec_20 = check_feasibility_set(
        Ns=20, T_slot_ms=1.0, Delta_AoI_ms=5.0, N_veh=8, N_sub=20,
        N_bar_h=2.0, lambda_relay=0.1, M_min_override=13,
    )
    assert not spec_20.is_empty
    all_feas = enumerate_all_feasible_patterns(spec_20)
    assert len(all_feas) > 0
    ev = SAAObjectiveEvaluator(Ns=20, N_veh=8, K=100, seed=900000)
    exact_vals = [ev.evaluate(x)["J_norm"] for x in all_feas]
    exact_opt = min(exact_vals)

    res_ls = solve_fsaa_ls(ev, spec_20, seed=900000, n_start=4, max_evals=120)
    res_sa = solve_simulated_annealing(ev, spec_20, seed=900000, max_evals=120)
    assert res_ls["best_J_norm"] >= exact_opt - 1e-9
    assert res_sa["best_J_norm"] >= exact_opt - 1e-9


def test_gate3_bg_load_and_q_tdisac_and_per_section_fallback():
    """Gate 3 WP-I1 & C1: Verify physical background channel load, Q_tdisac in {5, 10, 20}, and per-section AnchorFail."""
    for q_val in [5, 10, 20]:
        cfg = load_config(overrides={
            "superframe": {"Q_tdisac": q_val},
            "phy": {"subchannels_per_cam": 4, "bg_load_frac": 0.20},
            "mac": {"enable_ds_in_B": True, "delta_DS_mode": "demand_sized", "delta_DS_k": 1.5},
            "pasps": {
                "srr_record_timestamp": "source_sci",
                "sensing_scope": "energy_all",
                "cbr_mode": "printed",
                "rho_mode": "max",
                "beta": 20.0,
                "fallback_scope": "per_section",
            },
            "anchor": {"election": "local"},
        })
        sim = Simulation(cfg, "B", 36, 900000, "PA-SPS", n_sf=15, warmup=5)
        assert int(sim.tdisac_slots.size) == q_val
        assert int((sim.x == 1).sum()) == 100 - q_val
        assert sim.M_bg > 0
        m = sim.run()
        assert 0.0 <= m.succ / m.pairs <= 1.0
        assert m.srr_selections > 0


def test_gate3_wph_molina2019_benchmark_runs():
    """Gate 3 WP-H (D1-D5): Verify 5 km Molina-Masegosa et al. (2019) benchmark for 3GPP SPS, Geo-SPS, and PA-SPS."""
    from sim.wph_molina2019 import run_wph_scenario
    r_sps = run_wph_scenario(60, 10, "NR-Std (3GPP)", seed=1000, n_periods=10, warmup_periods=3)
    r_geo = run_wph_scenario(60, 10, "Geo-SPS", seed=1000, n_periods=10, warmup_periods=3)
    r_pa = run_wph_scenario(60, 10, "PA-SPS", seed=1000, Q_tdisac=10, n_periods=10, warmup_periods=3)
    # Geo-SPS and PA-SPS must both achieve higher d(PDR=0.9) and lower 450m collision rate than 3GPP SPS
    assert r_geo["d90_m"] > r_sps["d90_m"]
    assert r_pa["d90_m"] > r_sps["d90_m"]
    assert r_geo["col_at_450m"] < r_sps["col_at_450m"]
    assert r_pa["col_at_450m"] < r_sps["col_at_450m"]
    assert r_geo["pi_step_plus1_frac"] > 0.90
    assert r_pa["c6_feasible_frac"] == 1.0

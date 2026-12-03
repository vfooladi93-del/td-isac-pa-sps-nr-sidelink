"""Oracle-leak test (hard rule 3) across all Stage 0, Gate 1, and Gate 2 selector variants.

Distributed decisions may use only vehicle-local information.  We corrupt
every ground-truth entry that does not belong to the deciding vehicle and
remove the simulator's ground-truth handle; the decision must be unchanged.
The legacy election and the non-implementable oracle_srr_2rsl diagnostic are
positive controls: they read ground truth by design and the test must detect them.
"""
import copy

import numpy as np
import pytest

from sim.common import load_config
from sim.engine import Simulation
from sim.pa_sps import DIAGNOSTIC_ORACLE_SRR_READS_GROUND_TRUTH


def warm_sim(method, election="legacy_ground_truth", pasps_ov=None, n=30):
    ov = {"anchor": {"election": election}}
    if pasps_ov:
        ov["pasps"] = pasps_ov
    cfg = load_config(overrides=ov)
    sim = Simulation(cfg, "B", 36, 1234, method, n_sf=n, warmup=0)
    for t in range(n):
        sim.step(t)
    t = n
    st = sim.road.state(sim.veh, t * sim.Tsf / 1000.0)
    st["gsec"] = sim.road.global_section(st["area"], st["sec"])
    return sim, st, t


def corrupt_except(st, i, rng):
    bad = copy.deepcopy(st)
    for k, v in bad.items():
        v = np.array(v)
        mask = np.ones(len(v), bool)
        mask[i] = False
        if v.dtype.kind == "f":
            v[mask] = rng.normal(0, 1e4, v[mask].shape)
        else:
            v[mask] = rng.integers(0, 3, v[mask].shape)
        bad[k] = v
    return bad


def test_pa_sps_selector_uses_local_information_only():
    for method in ["PA-SPS", "PA-SPS-nSRR", "No-Fallback"]:
        sim, st, t = warm_sim(method)
        rng = np.random.default_rng(0)
        for i in range(0, sim.N, 5):
            state = copy.deepcopy(sim.mac_rng.bit_generator.state)
            r1 = sim.select(i, t * sim.Tsf, st)
            sim.mac_rng.bit_generator.state = state
            gt, sim.gt = sim.gt, None
            r2 = sim.select(i, t * sim.Tsf, corrupt_except(st, i, rng))
            sim.gt = gt
            assert r1 == r2, (method, i)


@pytest.mark.parametrize("sensing_scope", ["printed", "energy_all"])
@pytest.mark.parametrize("cbr_mode", ["printed", "drop"])
@pytest.mark.parametrize("rho_mode", ["sum", "max"])
def test_gate2_c3_selector_variants_use_local_information_only(sensing_scope, cbr_mode, rho_mode):
    pasps_ov = {"sensing_scope": sensing_scope, "cbr_mode": cbr_mode, "phi_mode": "window_mean", "rho_mode": rho_mode}
    sim, st, t = warm_sim("PA-SPS", election="local", pasps_ov=pasps_ov, n=20)
    rng = np.random.default_rng(42)
    for i in range(0, sim.N, 9):
        state = copy.deepcopy(sim.mac_rng.bit_generator.state)
        r1 = sim.select(i, t * sim.Tsf, st)
        sim.mac_rng.bit_generator.state = state
        gt, sim.gt = sim.gt, None
        r2 = sim.select(i, t * sim.Tsf, corrupt_except(st, i, rng))
        sim.gt = gt
        assert r1 == r2, (sensing_scope, cbr_mode, rho_mode, i)


def test_baseline_selectors_use_local_information_only():
    for method in ["NR-Std", "NR-Std (b)", "NR-Std-PARTITIONED", "CooSPS", "Geo-SPS"]:
        sim, st, t = warm_sim(method, n=20)
        rng = np.random.default_rng(0)
        for i in range(0, sim.N, 6):
            state = copy.deepcopy(sim.mac_rng.bit_generator.state)
            if method == "Geo-SPS":
                pi_bak = sim.geo_pi.copy()
                cnt_bak = sim.geo_tx_count.copy()
                w_bak = sim.geo_w_target.copy()
            r1 = sim.select(i, t * sim.Tsf, st)
            sim.mac_rng.bit_generator.state = state
            if method == "Geo-SPS":
                sim.geo_pi[:] = pi_bak
                sim.geo_tx_count[:] = cnt_bak
                sim.geo_w_target[:] = w_bak
            gt, sim.gt = sim.gt, None
            r2 = sim.select(i, t * sim.Tsf, corrupt_except(st, i, rng))
            sim.gt = gt
            assert r1 == r2, (method, i)


def test_local_election_uses_local_information_only():
    from sim.anchor import elect_local
    sim, st, t = warm_sim("PA-SPS", election="local")
    ref = elect_local(sim, st, t)
    rng = np.random.default_rng(1)
    for i in range(sim.N):
        bad = corrupt_except(st, i, rng)
        got = elect_local(sim, bad, t)
        assert ((i, st["gsec"][i]) in map(tuple, ref)) == ((i, st["gsec"][i]) in map(tuple, got))


def test_positive_control_legacy_election_reads_ground_truth():
    from legacy.election import LEGACY_READS_GROUND_TRUTH, elect
    sim, st, t = warm_sim("PA-SPS")
    a1 = elect(sim.road, st)
    rng = np.random.default_rng(2)
    st2 = copy.deepcopy(st)
    st2["xy"] = st["xy"] + rng.normal(0, 30, st["xy"].shape)
    a2 = elect(sim.road, st2)
    assert LEGACY_READS_GROUND_TRUTH and not np.array_equal(a1, a2)


def test_positive_control_oracle_srr_diagnostic_flagged():
    assert DIAGNOSTIC_ORACLE_SRR_READS_GROUND_TRUTH is True


def test_gate3_bg_load_and_per_section_fallback_use_local_information_only():
    """Gate 3 Oracle-Leak Check: Verify PA-SPS with bg_load_frac > 0 and per_section fallback is 100% oracle-free."""
    ov = {
        "superframe": {"Q_tdisac": 10},
        "phy": {"subchannels_per_cam": 4, "bg_load_frac": 0.40},
        "anchor": {"election": "local"},
        "pasps": {
            "srr_record_timestamp": "source_sci",
            "sensing_scope": "energy_all",
            "cbr_mode": "printed",
            "rho_mode": "max",
            "beta": 20.0,
            "fallback_scope": "per_section",
        },
    }
    cfg = load_config(overrides=ov)
    sim = Simulation(cfg, "B", 36, 1234, "PA-SPS", n_sf=15, warmup=0)
    for t in range(15):
        sim.step(t)
    t = 15
    st = sim.road.state(sim.veh, t * sim.Tsf / 1000.0)
    st["gsec"] = sim.road.global_section(st["area"], st["sec"])
    rng = np.random.default_rng(99)
    for i in range(0, sim.N, 6):
        state = copy.deepcopy(sim.mac_rng.bit_generator.state)
        r1 = sim.select(i, t * sim.Tsf, st)
        sim.mac_rng.bit_generator.state = state
        gt, sim.gt = sim.gt, None
        r2 = sim.select(i, t * sim.Tsf, corrupt_except(st, i, rng))
        sim.gt = gt
        assert r1 == r2, ("Gate3_bg_load_local_only", i)

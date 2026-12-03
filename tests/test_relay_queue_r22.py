"""Unit tests for R2.2 finite-buffer relay queue (Item 1c):
zero traffic, deterministic service, simultaneous arrivals, buffer overflow,
deadline expiry, flow conservation, no-service periods, extreme slot placement.
"""
from __future__ import annotations

import numpy as np

from sim.relay_queue import analytic_finite_chain, simulate_chain
from sim.superframe import uniform_pattern


def test_r22_zero_traffic():
    x = uniform_pattern(10, 100, offset=0)
    ana = analytic_finite_chain(2, 0.9, 0.0, x, capacity=10, max_retries=3)
    sim = simulate_chain(2, 0.9, 0.0, x, n_superframes=50, rng=np.random.default_rng(1), capacity=10, max_retries=3)
    assert sim.injected == 0 and sim.delivered == 0 and sim.conserved()
    assert ana["P_E"] == 0.0


def test_r22_deterministic_service():
    x = np.ones(100, dtype=np.int8)
    sim = simulate_chain(2, 1.0, 0.2, x, n_superframes=50, rng=np.random.default_rng(2), capacity=10, max_retries=3)
    assert sim.conserved()
    assert sim.retry_drop == 0 and sim.overflow == 0
    assert sim.src_delivered == sim.src_injected - sim.in_system


def test_r22_simultaneous_arrivals_and_flow_conservation():
    x = uniform_pattern(10, 100, offset=0)
    # 2 hops so hop 1 receives both local and forwarded arrivals in the same epoch
    sim = simulate_chain(2, 0.85, 0.45, x, n_superframes=80, rng=np.random.default_rng(3), capacity=10, max_retries=3)
    assert sim.conserved()
    assert sim.injected > 0 and sim.delivered > 0


def test_r22_buffer_overflow():
    x = uniform_pattern(20, 100, offset=0)
    sim = simulate_chain(2, 0.25, 0.90, x, n_superframes=50, rng=np.random.default_rng(4), capacity=2, max_retries=3)
    assert sim.conserved()
    assert sim.overflow > 0


def test_r22_deadline_expiry():
    x = uniform_pattern(10, 100, offset=0)
    # Tight deadline_ms=2.0 forces deadline drops under slow/failing service
    sim = simulate_chain(2, 0.30, 0.50, x, n_superframes=50, rng=np.random.default_rng(5), capacity=10, max_retries=3, deadline_ms=2.0)
    assert sim.conserved()
    assert sim.deadline_drop > 0


def test_r22_no_service_periods():
    # Zero communication service (p_succ = 0.0) -> zero deliveries, all packets drop or stay in system
    x = uniform_pattern(10, 100, offset=0)
    sim = simulate_chain(1, 0.0, 0.30, x, n_superframes=40, rng=np.random.default_rng(6), capacity=5, max_retries=2)
    assert sim.conserved()
    assert sim.delivered == 0 and (sim.retry_drop + sim.overflow) > 0


def test_r22_extreme_slot_placement():
    x_unif = uniform_pattern(20, 100, offset=0)
    x_block = np.ones(100, dtype=np.int8)
    x_block[:20] = 0
    s_u = simulate_chain(2, 0.85, 0.30, x_unif, n_superframes=60, rng=np.random.default_rng(7), capacity=10, max_retries=3)
    s_b = simulate_chain(2, 0.85, 0.30, x_block, n_superframes=60, rng=np.random.default_rng(7), capacity=10, max_retries=3)
    assert s_u.conserved() and s_b.conserved()
    assert float(np.mean(s_b.src_delays_ms)) > 0.0 and float(np.mean(s_u.src_delays_ms)) > 0.0

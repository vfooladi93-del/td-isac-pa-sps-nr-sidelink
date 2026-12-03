"""Unit tests for the corrected event-driven relay queue and exact finite-chain analytic surrogate (WP-B)."""
import itertools

import numpy as np
import pytest

from sim.relay_queue import analytic_finite_chain, build_comm_matrix, simulate_chain

ALL_COMM = np.ones(10, int)


def run(**kw):
    base = dict(H=1, p_succ=1.0, a_inj=0.0, x=ALL_COMM, n_superframes=200, rng=np.random.default_rng(1),
                capacity=10, max_retries=None)
    base.update(kw)
    return simulate_chain(**base)


def test_zero_traffic():
    st = run(a_inj=0.0, H=3)
    assert st.injected == 0 and st.delivered == 0 and st.attempts == 0
    assert st.mean_qlen == [0.0, 0.0, 0.0]
    an = analytic_finite_chain(3, 0.95, 0.0, ALL_COMM)
    assert an["D_ms"] == 0.0 and an["P_E"] == 0.0 and an["q_comm"] == [0.0, 0.0, 0.0]


def test_deterministic_service_mean_queue_is_a():
    """Service-first / late-arrival, Bernoulli(a), one-packet service per epoch:
    the post-arrival queue equals the arrival indicator -> mean a (not 1.5a)."""
    for a in [0.1, 0.5, 0.9]:
        st = run(a_inj=a, n_superframes=4000, rng=np.random.default_rng(7))
        assert st.mean_qlen[0] == pytest.approx(a, abs=0.01)
        assert st.overflow == 0 and st.retry_drop == 0
        # every packet waits exactly one epoch (1 ms)
        assert np.allclose(st.src_delays_ms, 1.0)
        an = analytic_finite_chain(1, 1.0, a, ALL_COMM, capacity=10, max_retries=None)
        assert an["q_comm_h1"] == pytest.approx(a, abs=1e-12)
        assert an["D_ms"] == pytest.approx(1.0, abs=1e-12)


def test_simultaneous_arrivals_two_hops():
    """A forwarded packet and a local injection arrive at hop 2 in the same
    epoch: both are queued, FIFO order is forwarded-after-local per step order."""
    n_ep = 6
    arr = np.zeros((n_ep, 2), int)
    arr[0, 0] = 1        # source packet at hop 1, epoch 0
    arr[1, 1] = 1        # local packet at hop 2, epoch 1 (same epoch as forward)
    st = run(H=2, arrivals=arr, n_superframes=1, x=np.ones(n_ep, int))
    assert st.injected == 2 and st.delivered == 2
    assert st.src_delays_ms == [3.0]
    assert st.conserved()


def test_overflow():
    arr = np.zeros((5, 1), int)
    arr[0, 0] = 5
    st = run(arrivals=arr, n_superframes=1, x=np.ones(5, int), capacity=3, p_succ=0.0, max_retries=None)
    assert st.overflow == 2 and st.in_system == 3 and st.conserved()


def test_deadline_expiry():
    arr = np.zeros((20, 1), int)
    arr[0, 0] = 1
    st = run(arrivals=arr, n_superframes=1, x=np.ones(20, int), p_succ=0.0, deadline_ms=5.0, max_retries=None)
    assert st.deadline_drop == 1 and st.delivered == 0 and st.conserved()


def test_retry_drop():
    arr = np.zeros((10, 1), int)
    arr[0, 0] = 1
    st = run(arrivals=arr, n_superframes=1, x=np.ones(10, int), p_succ=0.0, max_retries=2)
    assert st.retry_drop == 1 and st.attempts == 3 and st.conserved()


def test_flow_conservation_random():
    for seed in range(5):
        st = run(H=3, a_inj=[0.3, 0.2, 0.1], p_succ=[0.9, 0.8, 0.95], capacity=4, max_retries=2, deadline_ms=30.0,
                 n_superframes=50, rng=np.random.default_rng(seed), arrival_model="poisson")
        assert st.conserved()


def test_no_service_periods():
    """Slots 0..49 are TD-ISAC: nothing is served (or arrives) there; a packet
    injected at the last communication slot of SF 0 waits across the gap."""
    x = np.r_[np.zeros(50, int), np.ones(50, int)]
    arr = np.zeros((50 * 2, 1), int)
    arr[49, 0] = 1                                  # last comm epoch of SF 0 (slot 99)
    st = run(arrivals=arr, n_superframes=2, x=x)
    assert st.src_delays_ms == [51.0]               # served at slot 50 of SF 1 = 150 ms; arrived 99 ms


def test_extreme_slot_placement_delay_depends_on_phase():
    """Same M and the same wall-clock arrival rate, contiguous vs uniform
    TD-ISAC placement: the mean delay differs, so T_SF/M is not an exact
    epoch-to-ms conversion. Both event simulator and periodic finite chain capture this."""
    Ns, Q = 100, 20
    contiguous = np.r_[np.zeros(Q, int), np.ones(Ns - Q, int)]
    uniform = np.ones(Ns, int)
    uniform[::5] = 0
    res = {}
    an_res = {}
    for name, x in [("contiguous", contiguous), ("uniform", uniform)]:
        st = run(x=x, a_inj=0.1, p_succ=0.9, n_superframes=1500, rng=np.random.default_rng(3),
                 arrival_clock="slot")
        res[name] = np.mean(st.src_delays_ms)
        an_res[name] = analytic_finite_chain(1, 0.9, 0.1, x, capacity=10, max_retries=None, arrival_clock="slot")["D_ms"]
    assert res["contiguous"] - res["uniform"] > 1.0
    assert an_res["contiguous"] - an_res["uniform"] > 1.0
    assert res["contiguous"] == pytest.approx(an_res["contiguous"], abs=0.1)
    assert res["uniform"] == pytest.approx(an_res["uniform"], abs=0.1)


def test_epoch_clock_hides_placement_effect():
    """Documented counter-example: with per-epoch arrivals (legacy Eq. 41
    convention) the placement effect disappears in both simulation and analytic chain."""
    Ns, Q = 100, 20
    c = np.r_[np.zeros(Q, int), np.ones(Ns - Q, int)]
    u = np.ones(Ns, int)
    u[::5] = 0
    d = [np.mean(run(x=x, a_inj=0.1, p_succ=0.9, n_superframes=1500, rng=np.random.default_rng(3)).src_delays_ms)
         for x in (c, u)]
    assert abs(d[0] - d[1]) < 0.5
    an_c = analytic_finite_chain(1, 0.9, 0.1, c, capacity=10, max_retries=None, arrival_clock="epoch")["D_ms"]
    an_u = analytic_finite_chain(1, 0.9, 0.1, u, capacity=10, max_retries=None, arrival_clock="epoch")["D_ms"]
    assert an_c == pytest.approx(an_u, abs=1e-12)


def exact_mean_queue(a, p, C):
    """Exact stationary mean of the post-arrival queue for H = 1, Bernoulli(a)
    arrivals, success prob p, capacity C, unlimited retries, service-first."""
    S = C + 1
    T = np.zeros((S, S))
    for q in range(S):
        for served, ps in [(1, p), (0, 1 - p)] if q > 0 else [(0, 1.0)]:
            q1 = q - served
            for arr, pa in [(1, a), (0, 1 - a)]:
                T[q, min(q1 + arr, C)] += ps * pa
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    return float(pi @ np.arange(S))


@pytest.mark.parametrize("a,p,C", [(0.3, 0.6, 2), (0.5, 0.7, 3), (0.2, 0.9, 1)])
def test_small_exact_enumeration(a, p, C):
    st = run(a_inj=a, p_succ=p, capacity=C, n_superframes=6000, rng=np.random.default_rng(11), max_retries=None)
    eq = exact_mean_queue(a, p, C)
    an = analytic_finite_chain(1, p, a, ALL_COMM, capacity=C, max_retries=None)["q_comm_h1"]
    assert an == pytest.approx(eq, abs=1e-12)
    assert st.mean_qlen[0] == pytest.approx(eq, abs=0.02)


def test_exact_trace_enumeration_tiny():
    """Enumerate all arrival/success sequences of length 3 for H = 1, C = 1 and
    check conservation on every path."""
    for arr_bits in itertools.product([0, 1], repeat=3):
        for succ_bits in itertools.product([0, 1], repeat=3):
            st = run(arrivals=np.array(arr_bits)[:, None], succ_draws=np.array(succ_bits, bool)[:, None],
                     n_superframes=1, x=np.ones(3, int), capacity=1)
            assert st.conserved()


def test_exact_path_distribution_matches_markov_chain_matrix():
    """WP-B exact enumeration over all 4^T binary (arrival, service) sample paths
    with finite capacity C=2 and finite retry limit R_max=1 over T=5 epochs:
    the probability-weighted path average of simulator outputs matches the T-step
    transition matrix evolution of build_comm_matrix to machine precision."""
    T_steps = 5
    a, p = 0.4, 0.65
    C, Rmax = 2, 1
    R = Rmax + 1
    Tc, dep_c, rdrop_c, ovf_c, _ = build_comm_matrix(a, 0.0, p, capacity=C, max_retries=Rmax)
    q_vec = np.array([0] + [q for q in range(1, C + 1) for _ in range(R)], float)

    # Analytic T-step evolution starting from empty queue (state 0)
    dist = np.zeros(1 + C * R)
    dist[0] = 1.0
    an_q_sum = 0.0
    an_dep = 0.0
    an_rdrop = 0.0
    an_ovf = 0.0
    for _ in range(T_steps):
        an_dep += float(dist @ dep_c)
        an_rdrop += float(dist @ rdrop_c)
        an_ovf += float(dist @ ovf_c)
        dist = dist @ Tc
        an_q_sum += float(dist @ q_vec)
    an_q_mean = an_q_sum / T_steps

    # Exhaustive enumeration over all 2^T arrival bitstrings and 2^T service bitstrings
    sim_q_mean = 0.0
    sim_dep = 0.0
    sim_rdrop = 0.0
    sim_ovf = 0.0
    for arr_bits in itertools.product([0, 1], repeat=T_steps):
        n_a = sum(arr_bits)
        p_arr = (a ** n_a) * ((1.0 - a) ** (T_steps - n_a))
        for succ_bits in itertools.product([0, 1], repeat=T_steps):
            n_s = sum(succ_bits)
            p_srv = (p ** n_s) * ((1.0 - p) ** (T_steps - n_s))
            w = p_arr * p_srv
            st = simulate_chain(
                H=1, p_succ=p, a_inj=a, x=np.ones(T_steps, int), n_superframes=1,
                capacity=C, max_retries=Rmax,
                arrivals=np.array(arr_bits)[:, None],
                succ_draws=np.array(succ_bits, bool)[:, None],
            )
            assert st.conserved()
            sim_q_mean += w * st.mean_qlen[0]
            sim_dep += w * st.delivered
            sim_rdrop += w * st.retry_drop
            sim_ovf += w * st.overflow

    assert sim_q_mean == pytest.approx(an_q_mean, abs=1e-12)
    assert sim_dep == pytest.approx(an_dep, abs=1e-12)
    assert sim_rdrop == pytest.approx(an_rdrop, abs=1e-12)
    assert sim_ovf == pytest.approx(an_ovf, abs=1e-12)

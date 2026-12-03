# Paper mapping: Dedicated-Slot (DS) relay queue ranking surrogate (Sec. IV-D, Supplement S-Relay).
"""Explicit per-packet, event-driven relay queue and exact finite-chain analytic surrogate (WP-B / R2.2).

1. Event Simulator (``simulate_chain``):
   A chain of H relay buffers (hops).  Time advances slot by slot; the slot
   pattern x of the superframe is repeated, and a buffer can be served ONLY in a
   communication slot (x_j = 1).  Every buffer is a finite FIFO of capacity C.

   Per communication epoch (= one communication slot), in this order
   (service-first / late-arrival convention of Sec. IV-B):
     1. expire packets whose age exceeds the deadline (counted as deadline drops);
     2. each non-empty buffer attempts its head-of-line packet once; success with
        probability p_succ[h] (independent draws).  On success the packet leaves
        hop h and is enqueued at hop h+1 (or delivered if h = H) but becomes
        eligible for service only from the next epoch.  On failure the retry
        counter grows; after ``max_retries`` failed retransmissions the packet is
        dropped (retry drop).  max_retries = None means unlimited retries;
     3. local injections arrive (count per hop per epoch from ``arrivals``);
        arrivals that find the buffer full are dropped (overflow);
     4. forwarded packets from step 2 are appended (overflow-checked as well).

   Flow conservation:
       injected = delivered + drops(overflow + retry + deadline) + in_system.

2. Exact Finite-Chain Analytic Surrogate (``analytic_finite_chain``):
   Models each hop h's buffer as an exact discrete-time Markov chain on the
   1 + C * (R_max + 1) state space:
       s = 0        : empty buffer (q = 0)
       s = (q, r)   : queue occupancy q in {1..C}, head-of-line retry count r in {0..R_max}
   (All queued packets behind the head-of-line packet have 0 prior attempts.)
   Supports both:
     * ``arrival_clock="epoch"`` : stationary analysis of T_comm per communication epoch,
                                   with wall-clock delay scaled by (N_s / M(x)) * T_slot_ms;
     * ``arrival_clock="slot"``  : exact periodic Markov chain across the N_s slots of
                                   superframe pattern x (alternating T_comm at x_j = 1 and
                                   arrival-only T_isac at x_j = 0), propagating slot-dependent
                                   forwarded departure probabilities p_fwd[j] from hop h to h+1.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class QueueStats:
    injected: int = 0
    delivered: int = 0
    overflow: int = 0
    retry_drop: int = 0
    deadline_drop: int = 0
    in_system: int = 0
    src_injected: int = 0
    src_delivered: int = 0
    src_delays_ms: list = field(default_factory=list)
    mean_qlen: list = field(default_factory=list)
    mean_qlen_slot: list = field(default_factory=list)
    attempts: int = 0
    epochs: int = 0
    slots: int = 0

    def conserved(self):
        return self.injected == self.delivered + self.overflow + self.retry_drop + self.deadline_drop + self.in_system


def simulate_chain(H, p_succ, a_inj, x, n_superframes, rng=None, capacity=10, max_retries=3,
                   deadline_ms=np.inf, T_slot_ms=1.0, arrival_model="bernoulli", arrivals=None,
                   succ_draws=None, warmup_sf=0, arrival_clock="epoch"):
    """Run the chain; returns QueueStats.  ``arrivals``/``succ_draws`` may be
    supplied as arrays (n_epochs, H) for exact-trace unit tests.

    arrival_clock: "epoch" -> a_inj is a probability/mean per communication
    epoch and arrivals occur only at communication slots (legacy convention of
    Eq. 41); "slot" -> a_inj is per wall-clock slot and arrivals also occur in
    TD-ISAC slots, where they wait for the next communication slot."""
    if rng is None:
        rng = np.random.default_rng(0)
    x = np.asarray(x)
    Ns = x.size
    p_succ = np.broadcast_to(np.asarray(p_succ, float), (H,))
    a_inj = np.broadcast_to(np.asarray(a_inj, float), (H,))
    bufs = [deque() for _ in range(H)]          # items: [gen_ms, retries, is_src, measured]
    st = QueueStats()
    qsum = np.zeros(H)
    qsum_slot = np.zeros(H)
    ep = 0
    ep_arr = 0
    for sf in range(n_superframes):
        for j in range(Ns):
            comm = x[j] == 1
            if not comm and arrival_clock != "slot":
                continue
            now = (sf * Ns + j) * T_slot_ms
            measured = sf >= warmup_sf
            if not comm:
                ep_arr = _inject(bufs, st, H, arrivals, ep_arr, arrival_model, a_inj, rng, capacity, now, measured)
                if measured:
                    qsum_slot += [len(b) for b in bufs]
                    st.slots += 1
                continue
            # 1. deadline expiry
            for b in bufs:
                while b and now - b[0][0] > deadline_ms:
                    b.popleft()
                    st.deadline_drop += 1
            # 2. service
            moved = []
            for h in range(H):
                if not bufs[h]:
                    continue
                st.attempts += 1
                ok = (succ_draws[ep, h] if succ_draws is not None else rng.random() < p_succ[h])
                pkt = bufs[h][0]
                if ok:
                    bufs[h].popleft()
                    if h == H - 1:
                        st.delivered += 1
                        if pkt[2]:
                            if pkt[3]:
                                st.src_delivered += 1
                                st.src_delays_ms.append(now - pkt[0])
                    else:
                        moved.append((h + 1, pkt))
                else:
                    pkt[1] += 1
                    if max_retries is not None and pkt[1] > max_retries:
                        bufs[h].popleft()
                        st.retry_drop += 1
            # 3. local injections
            ep_arr = _inject(bufs, st, H, arrivals, ep_arr, arrival_model, a_inj, rng, capacity, now, measured)
            # 4. forwarded arrivals (eligible from next epoch)
            for h, pkt in moved:
                pkt[1] = 0
                if len(bufs[h]) >= capacity:
                    st.overflow += 1
                else:
                    bufs[h].append(pkt)
            if measured:
                lens = [len(b) for b in bufs]
                qsum += lens
                qsum_slot += lens
                st.epochs += 1
                st.slots += 1
            ep += 1
    st.in_system = sum(len(b) for b in bufs)
    st.mean_qlen = (qsum / max(st.epochs, 1)).tolist()
    st.mean_qlen_slot = (qsum_slot / max(st.slots, 1)).tolist()
    return st


def _inject(bufs, st, H, arrivals, ep_arr, arrival_model, a_inj, rng, capacity, now, measured):
    for h in range(H):
        if arrivals is not None:
            n = int(arrivals[ep_arr, h])
        elif arrival_model == "bernoulli":
            n = int(rng.random() < a_inj[h])
        else:
            n = int(rng.poisson(a_inj[h]))
        for _ in range(n):
            st.injected += 1
            is_src = h == 0
            if is_src and measured:
                st.src_injected += 1
            if len(bufs[h]) >= capacity:
                st.overflow += 1
            else:
                bufs[h].append([now, 0, is_src, measured])
    return ep_arr + 1


# ----------------------------------------------------------------------
# Exact Finite-Chain Analytic Surrogate (WP-B)
# ----------------------------------------------------------------------
def build_comm_matrix(a_inj: float, p_fwd: float, p_succ: float, capacity: int = 10, max_retries: int | None = 3):
    """Build single-epoch transition matrix T_comm and rate vectors on 1 + C*(R_max+1) states."""
    R = (max_retries + 1) if max_retries is not None else 1
    nS = 1 + capacity * R

    def idx(q, r):
        return 0 if q == 0 else 1 + (q - 1) * R + r

    p0 = (1.0 - a_inj) * (1.0 - p_fwd)
    p1 = a_inj * (1.0 - p_fwd) + (1.0 - a_inj) * p_fwd
    p2 = a_inj * p_fwd

    T_comm = np.zeros((nS, nS))
    dep_comm = np.zeros(nS)
    rdrop_comm = np.zeros(nS)
    ovf_comm = np.zeros(nS)
    acc_comm = np.zeros(nS)

    for s in range(nS):
        if s == 0:
            post_srv = [(1.0, 0, 0, 0, 0)]
        else:
            q = (s - 1) // R + 1
            r = (s - 1) % R
            if max_retries is not None and r == max_retries:
                post_srv = [
                    (p_succ, q - 1, 0, 1, 0),
                    (1.0 - p_succ, q - 1, 0, 0, 1),
                ]
            else:
                rn = (r + 1) if max_retries is not None else 0
                post_srv = [
                    (p_succ, q - 1, 0, 1, 0),
                    (1.0 - p_succ, q, rn, 0, 0),
                ]
        for ps, q1, r1, dep, rdrop in post_srv:
            dep_comm[s] += ps * dep
            rdrop_comm[s] += ps * rdrop
            for k_arr, pk in [(0, p0), (1, p1), (2, p2)]:
                if pk == 0.0:
                    continue
                q2 = min(capacity, q1 + k_arr)
                acc_comm[s] += ps * pk * (q2 - q1)
                ovf_comm[s] += ps * pk * max(0, (q1 + k_arr) - capacity)
                r2 = r1 if q1 > 0 else 0
                T_comm[s, idx(q2, r2)] += ps * pk

    return T_comm, dep_comm, rdrop_comm, ovf_comm, acc_comm


def build_isac_matrix(a_inj: float, capacity: int = 10, max_retries: int | None = 3):
    """Build single-slot transition matrix T_isac for a TD-ISAC slot (no service, local arrival only)."""
    R = (max_retries + 1) if max_retries is not None else 1
    nS = 1 + capacity * R

    def idx(q, r):
        return 0 if q == 0 else 1 + (q - 1) * R + r

    T_isac = np.zeros((nS, nS))
    ovf_isac = np.zeros(nS)
    acc_isac = np.zeros(nS)
    for s in range(nS):
        q1 = 0 if s == 0 else (s - 1) // R + 1
        r1 = 0 if s == 0 else (s - 1) % R
        for k_arr, pk in [(0, 1.0 - a_inj), (1, a_inj)]:
            if pk == 0.0:
                continue
            q2 = min(capacity, q1 + k_arr)
            acc_isac[s] += pk * (q2 - q1)
            ovf_isac[s] += pk * max(0, (q1 + k_arr) - capacity)
            r2 = r1 if q1 > 0 else 0
            T_isac[s, idx(q2, r2)] += pk
    return T_isac, ovf_isac, acc_isac


def stationary_distribution(T: np.ndarray) -> np.ndarray:
    """Solve pi @ T = pi, sum(pi) = 1 for an ergodic finite Markov chain."""
    nS = T.shape[0]
    A = T.T - np.eye(nS)
    A[-1, :] = 1.0
    b = np.zeros(nS)
    b[-1] = 1.0
    try:
        pi = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.maximum(pi, 0.0)
    s = pi.sum()
    return pi / s if s > 0 else np.eye(1, nS, 0).ravel()


def analytic_finite_chain(H: int, p_succ, a_inj, x, capacity: int = 10, max_retries: int | None = 3,
                          T_slot_ms: float = 1.0, arrival_clock: str = "epoch") -> dict:
    """Exact finite-chain analytic surrogate over H hops under 'epoch' or 'slot' arrival clock."""
    x = np.asarray(x, int)
    Ns = x.size
    M = int(x.sum())
    R = (max_retries + 1) if max_retries is not None else 1
    q_vec = np.array([0] + [q for q in range(1, capacity + 1) for _ in range(R)], dtype=float)
    p_succ = np.broadcast_to(np.asarray(p_succ, float), (H,))
    a_inj = np.broadcast_to(np.asarray(a_inj, float), (H,))

    hop_delays_ms = []
    hop_q_comm = []
    hop_q_slot = []
    hop_surv = []
    hop_ovf = []
    hop_rdrop = []

    if arrival_clock == "epoch":
        p_fwd = 0.0
        for h in range(H):
            Tc, dep_c, rdrop_c, ovf_c, acc_c = build_comm_matrix(
                float(a_inj[h]), p_fwd, float(p_succ[h]), capacity, max_retries
            )
            pi = stationary_distribution(Tc)
            q_mean = float(pi @ q_vec)
            mu_dep = float(pi @ dep_c)
            rdrop = float(pi @ rdrop_c)
            ovf = float(pi @ ovf_c)
            offered = float(a_inj[h]) + p_fwd
            # Little's Law in communication epochs, converted to wall-clock ms via Ns / M
            d_ms = (q_mean / max(mu_dep, 1e-12)) * (Ns / M) * T_slot_ms if offered > 0 else 0.0
            surv = min(1.0, mu_dep / offered) if offered > 0 else 1.0
            hop_delays_ms.append(d_ms)
            hop_q_comm.append(q_mean)
            hop_q_slot.append(q_mean)
            hop_surv.append(surv)
            hop_ovf.append(ovf / max(offered, 1e-12))
            hop_rdrop.append(rdrop / max(offered, 1e-12))
            p_fwd = mu_dep
    else:
        # Periodic finite Markov chain across the Ns slots of superframe pattern x
        p_fwd_slot = np.zeros(Ns)
        for h in range(H):
            Ti, ovf_i, acc_i = build_isac_matrix(float(a_inj[h]), capacity, max_retries)
            T_slots = []
            dep_slots = []
            rdrop_slots = []
            ovf_slots = []
            for j in range(Ns):
                if x[j] == 1:
                    Tc, dep_c, rdrop_c, ovf_c, _ = build_comm_matrix(
                        float(a_inj[h]), float(p_fwd_slot[j]), float(p_succ[h]), capacity, max_retries
                    )
                    T_slots.append(Tc)
                    dep_slots.append(dep_c)
                    rdrop_slots.append(rdrop_c)
                    ovf_slots.append(ovf_c)
                else:
                    T_slots.append(Ti)
                    dep_slots.append(None)
                    rdrop_slots.append(None)
                    ovf_slots.append(ovf_i)
            Tsf = np.eye(1 + capacity * R)
            for j in range(Ns):
                Tsf = Tsf @ T_slots[j]
            pi = stationary_distribution(Tsf)
            q_comm_list = []
            q_all_list = []
            dep_sum = 0.0
            rdrop_sum = 0.0
            ovf_sum = 0.0
            offered_sum = 0.0
            new_pfwd = np.zeros(Ns)
            for j in range(Ns):
                if x[j] == 1:
                    dj = float(pi @ dep_slots[j])
                    dep_sum += dj
                    rdrop_sum += float(pi @ rdrop_slots[j])
                    ovf_sum += float(pi @ ovf_slots[j])
                    offered_sum += float(a_inj[h]) + float(p_fwd_slot[j])
                    new_pfwd[j] = dj
                    pi = pi @ T_slots[j]
                    q_comm_list.append(float(pi @ q_vec))
                else:
                    ovf_sum += float(pi @ ovf_slots[j])
                    offered_sum += float(a_inj[h])
                    pi = pi @ T_slots[j]
                q_all_list.append(float(pi @ q_vec))
            q_comm = float(np.mean(q_comm_list))
            q_slot = float(np.mean(q_all_list))
            d_ms = (float(np.sum(q_all_list)) / max(dep_sum, 1e-12)) * T_slot_ms if offered_sum > 0 else 0.0
            surv = min(1.0, dep_sum / offered_sum) if offered_sum > 0 else 1.0
            hop_delays_ms.append(d_ms)
            hop_q_comm.append(q_comm)
            hop_q_slot.append(q_slot)
            hop_surv.append(surv)
            hop_ovf.append(ovf_sum / max(offered_sum, 1e-12))
            hop_rdrop.append(rdrop_sum / max(offered_sum, 1e-12))
            p_fwd_slot = new_pfwd

    return dict(
        D_ms=float(np.sum(hop_delays_ms)),
        P_E=float(1.0 - np.prod(hop_surv)),
        hop_delays_ms=hop_delays_ms,
        q_comm=hop_q_comm,
        q_slot=hop_q_slot,
        q_comm_h1=hop_q_comm[0],
        q_slot_h1=hop_q_slot[0],
        hop_surv=hop_surv,
        hop_ovf=hop_ovf,
        hop_rdrop=hop_rdrop,
    )

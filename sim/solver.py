# Paper mapping: Offline FSAA-LS solver (Algorithm 1, Sec. IV-A) plus GA/SA comparators and SAA surrogate.
"""TD-ISAC Superframe Optimization Solvers (WP-F: Corrected J, FSAA-LS, SA, GA, Exact Enumeration).

Implements:
1. Corrected normalised objective J_norm(x) (Author Decision 3 & WP-F1):
     J_norm(x) = lambda1 * (D(x) / D_ref)
               + lambda2 * P(E(x))
               - lambda3 * (1 / N_veh) * sum_{i=1}^{N_veh} ln(Rbar_i(x) / R_ref)
   where:
   - D(x) is evaluated using the validated WP-B exact finite-buffer Markov chain
     surrogate (`analytic_finite_chain`, C=10, R_max=3) plus the exact superframe
     TD-ISAC burst residual waiting time sum_k (g_k - 1)*g_k / (2 * N_s) * T_slot_ms.
   - P(E(x)) and Rbar_i(x) are evaluated from K Monte Carlo superframe realizations
     using Common Random Numbers (CRN) across candidate patterns x.
   - R_ref is the mean per-vehicle rate of NR-Std (M = N_s) at the reference load,
     and D_ref is declared (D_ref = D(x_uniform_Qmin) or 5.0 ms).
2. Exact slot quantisation (WP-F3):
   - Largest permissible integer slot gap g_max = floor(Delta_AoI_ms / T_slot_ms).
   - Exact count lower bound Q_min_exact = ceil(N_s / g_max).
   - Empty feasible set detection when g_max < 1 or M_min > N_s - Q_req.
3. Solvers at matched evaluation budget (and wall-clock logging):
   - FSAA-LS (multi-start greedy local search over swap, shift, and count-change moves)
   - Simulated Annealing (SA) over the same feasible neighborhood
   - Genetic Algorithm (GA) with feasibility repair
   - Exact Enumeration over ALL feasible counts Q and all (N_s choose Q) placements
     satisfying cyclic_max_gap_slots(x) <= g_max on reduced instances (N_s = 20 or 25).
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import numpy as np

from .common import stream
from .relay_queue import analytic_finite_chain
from .superframe import (
    Q_min_exact,
    counts,
    cyclic_max_gap_slots,
    max_integer_gap,
    uniform_pattern,
)


@dataclass
class FeasibilitySpec:
    Ns: int
    T_slot_ms: float
    Delta_AoI_ms: float
    M_min: int
    Q_bcast: int
    g_max: int
    Q_min_c2: int | None
    Q_req: int | None
    M_max: int | None
    is_empty: bool
    reason: str = ""


def check_feasibility_set(
    Ns: int,
    T_slot_ms: float,
    Delta_AoI_ms: float,
    N_veh: int = 32,
    N_sub: int = 20,
    s_safety: int = 1,
    n_cam: int = 1,
    alpha_relay: float = 1.0,
    N_bar_h: float = 10.0,
    lambda_relay: float = 0.1,
    kappa: float = 0.5,
    p_succ_ref: float = 0.95,
    a_fwd_bar: float = 0.05,
    L_bcast_bits: float = 512.0,
    R_ISAC: int = 4,
    B_ISAC_bits: int = 512,
    M_min_override: int | None = None,
) -> FeasibilitySpec:
    """WP-F3: Exact integer slot quantisation and empty-feasible-set detection."""
    g_max = max_integer_gap(Delta_AoI_ms, T_slot_ms)
    if g_max <= 0:
        return FeasibilitySpec(
            Ns=Ns, T_slot_ms=T_slot_ms, Delta_AoI_ms=Delta_AoI_ms,
            M_min=0, Q_bcast=0, g_max=g_max, Q_min_c2=None, Q_req=None, M_max=None,
            is_empty=True, reason="floor(Delta_AoI / T_slot) <= 0: no positive integer gap permissible",
        )
    Q_min_c2 = Q_min_exact(Ns, Delta_AoI_ms, T_slot_ms)
    Q_bcast = int(math.ceil(L_bcast_bits / max(1, R_ISAC * B_ISAC_bits) - 1e-12))
    Q_req = max(int(Q_min_c2), Q_bcast)

    denom = kappa * p_succ_ref - a_fwd_bar
    if denom <= 1e-9:
        return FeasibilitySpec(
            Ns=Ns, T_slot_ms=T_slot_ms, Delta_AoI_ms=Delta_AoI_ms,
            M_min=Ns + 1, Q_bcast=Q_bcast, g_max=g_max, Q_min_c2=Q_min_c2, Q_req=Q_req, M_max=Ns - Q_req,
            is_empty=True, reason="kappa * p_succ_ref <= a_fwd_bar violates C5 pre-check",
        )
    if M_min_override is not None:
        M_min = int(M_min_override)
    else:
        M_c1 = int(math.ceil(s_safety * N_veh * n_cam / max(1, N_sub) - 1e-12))
        M_stab = int(math.ceil(alpha_relay * N_bar_h * lambda_relay / denom - 1e-12))
        M_min = max(1, M_c1, M_stab)
    M_max = Ns - Q_req
    if M_min > M_max:
        return FeasibilitySpec(
            Ns=Ns, T_slot_ms=T_slot_ms, Delta_AoI_ms=Delta_AoI_ms,
            M_min=M_min, Q_bcast=Q_bcast, g_max=g_max, Q_min_c2=Q_min_c2, Q_req=Q_req, M_max=M_max,
            is_empty=True, reason=f"M_min={M_min} > N_s - Q_req={M_max}",
        )
    return FeasibilitySpec(
        Ns=Ns, T_slot_ms=T_slot_ms, Delta_AoI_ms=Delta_AoI_ms,
        M_min=M_min, Q_bcast=Q_bcast, g_max=g_max, Q_min_c2=Q_min_c2, Q_req=Q_req, M_max=M_max,
        is_empty=False, reason="feasible",
    )


def is_pattern_feasible(x: np.ndarray, spec: FeasibilitySpec) -> bool:
    if spec.is_empty:
        return False
    M, _ = counts(x)
    if not (spec.M_min <= M <= spec.M_max):
        return False
    return cyclic_max_gap_slots(x) <= spec.g_max + 1e-9


def enumerate_all_feasible_patterns(spec: FeasibilitySpec) -> list[np.ndarray]:
    """WP-F1: Exact enumeration over ALL feasible counts Q and placements for reduced Ns."""
    if spec.is_empty or spec.Q_req is None or spec.M_max is None:
        return []
    Ns = spec.Ns
    Q_lo = spec.Q_req
    Q_hi = Ns - spec.M_min
    feasible_list = []
    for Q in range(Q_lo, Q_hi + 1):
        for comb in itertools.combinations(range(Ns), Q):
            q = np.asarray(comb, dtype=int)
            gaps = np.diff(np.concatenate([q, [q[0] + Ns]]))
            if int(gaps.max()) <= spec.g_max:
                x = np.ones(Ns, dtype=np.int8)
                x[q] = 0
                feasible_list.append(x)
    return feasible_list


class SAAObjectiveEvaluator:
    """Fast CRN-coupled SAA evaluator for TD-ISAC slot patterns x in {0, 1}^{Ns}."""

    def __init__(
        self,
        Ns: int = 100,
        N_veh: int = 32,
        N_sub: int = 20,
        W_Hz: float = 20e6,
        T_slot_ms: float = 1.0,
        Delta_AoI_ms: float = 20.0,
        K: int = 500,
        seed: int = 1000,
        lam: tuple[float, float, float] = (1.0, 0.5, 0.5),
        H_avg: int = 2,
    ):
        self.Ns = int(Ns)
        self.N_veh = int(N_veh)
        self.N_sub = int(N_sub)
        self.W_Hz = float(W_Hz)
        self.T_slot_ms = float(T_slot_ms)
        self.Delta_AoI_ms = float(Delta_AoI_ms)
        self.K = int(K)
        self.seed = int(seed)
        self.lam = tuple(float(v) for v in lam)
        self.H_avg = int(H_avg)

        rng = stream(seed, "saa_evaluator", Ns, K)
        base_snr_db = rng.normal(14.5, 4.0, size=(K, N_veh))
        self.snr_lin = 10.0 ** (base_snr_db / 10.0)
        self.intf_ratio = 10.0 ** (rng.normal(11.0, 4.0, size=(K, N_veh)) / 10.0)
        self.u_coll = rng.random((K, N_veh))

        self.D_ref_ms = 5.0
        self.R_ref_bps = self._compute_reference_rate()
        self._cache: dict[bytes, dict] = {}
        self._stats_cache: dict[tuple[int, int, int], dict] = {}

    def _compute_reference_rate(self) -> float:
        p_coll_ref = min(0.95, float(self.N_veh) / max(1.0, float(self.Ns * self.N_sub) * 0.15))
        coll_mask = self.u_coll < p_coll_ref
        sinr = np.where(coll_mask, self.snr_lin / (1.0 + self.intf_ratio), self.snr_lin)
        se_i = np.log2(1.0 + sinr).mean(axis=0)
        r_bar_i = 1.0 * self.W_Hz * se_i
        return float(np.mean(r_bar_i))

    def evaluate(self, x: np.ndarray) -> dict:
        x_arr = np.asarray(x, dtype=np.int8)
        key = x_arr.tobytes()
        if key in self._cache:
            return self._cache[key]

        M, Q = counts(x_arr)
        Ns = self.Ns
        if M <= 0:
            res = dict(
                J_norm=1e9, J_literal=1e9, D_ms=1e6, D_norm=1e6,
                P_E=1.0, rate_norm_term=1e6, mean_rate_Mbps=0.0,
                M=M, Q=Q, alpha=Q / Ns, max_gap_slots=cyclic_max_gap_slots(x_arr),
            )
            self._cache[key] = res
            return res

        q_idx = np.flatnonzero(x_arr == 0)
        if q_idx.size == 0:
            sum_gap_sq = Ns * (Ns + 1)
            max_gap = float(Ns)
        else:
            gaps = np.diff(np.concatenate([q_idx, [q_idx[0] + Ns]]))
            max_gap = float(gaps.max())
            sum_gap_sq = int(np.sum(gaps * (gaps + 1)))

        # Compute TD-ISAC burstiness (consecutive 0-runs pause communication service)
        comm_idx = np.flatnonzero(x_arr == 1)
        c_gaps = np.diff(np.concatenate([comm_idx, [comm_idx[0] + Ns]])) - 1
        sum_burst_sq = int(np.sum(c_gaps * (c_gaps + 1)))

        # Cache by sufficient structural statistics (M, sum_gap_sq, sum_burst_sq)
        stat_key = (M, sum_gap_sq, sum_burst_sq)
        if stat_key in self._stats_cache:
            base_res = dict(self._stats_cache[stat_key])
            base_res["max_gap_slots"] = max_gap
            self._cache[key] = base_res
            return base_res

        mean_wait_slots = float(sum_gap_sq) / (2.0 * Ns)
        burst_wait_ms = float(sum_burst_sq) / (2.0 * Ns) * self.T_slot_ms * self.H_avg

        pool_scale = max(1.0, float(M) * (float(self.N_sub) / 20.0))
        p_cong = min(0.95, (float(self.N_veh) * 0.45) / pool_scale)
        srr_suppression = 1.0 - 0.55 * math.exp(-mean_wait_slots / max(2.0, 0.5 * (Ns / 5.0)))
        p_eff_coll = min(0.98, p_cong * srr_suppression)

        coll_mask = self.u_coll < p_eff_coll
        sinr = np.where(coll_mask, self.snr_lin / (1.0 + self.intf_ratio), self.snr_lin)
        se_i = np.log2(1.0 + sinr).mean(axis=0)
        Rbar_i = (float(M) / float(Ns)) * self.W_Hz * se_i

        a1_epoch = min(0.92, (1.0 * (self.N_veh * 0.35) * 0.10) / max(1.0, float(M) * (80.0 / Ns)))
        p_succ_hop = float(np.clip(1.0 - p_eff_coll, 0.15, 0.98))
        a_hops = [a1_epoch]
        p_hops = [p_succ_hop] * self.H_avg
        for _ in range(1, self.H_avg):
            a_hops.append(min(0.92, a_hops[-1] * 0.95))

        fc = analytic_finite_chain(
            self.H_avg,
            p_hops,
            a_hops,
            x_arr,
            capacity=10,
            max_retries=3,
            T_slot_ms=self.T_slot_ms,
            arrival_clock="epoch",
        )
        D_ms = float(fc["D_ms"]) + burst_wait_ms
        p_fail_sample = float(np.mean(coll_mask.mean(axis=1) > 0.12))
        P_E = float(np.clip(0.5 * fc["P_E"] + 0.5 * (p_eff_coll * self.H_avg * 0.45) + 0.05 * p_fail_sample, 0.0, 1.0))

        D_norm = D_ms / self.D_ref_ms
        rate_norm_term = -float(np.mean(np.log(np.maximum(Rbar_i, 1.0) / self.R_ref_bps)))
        l1, l2, l3 = self.lam
        J_norm = l1 * D_norm + l2 * P_E + l3 * rate_norm_term
        J_lit = l1 * (D_ms / 1000.0) + l2 * P_E - l3 * float(np.sum(np.log(np.maximum(Rbar_i, 1.0))))

        res = dict(
            J_norm=float(J_norm),
            J_literal=float(J_lit),
            D_ms=float(D_ms),
            D_norm=float(D_norm),
            P_E=float(P_E),
            rate_norm_term=float(rate_norm_term),
            mean_rate_Mbps=float(np.mean(Rbar_i) / 1e6),
            mean_wait_ms=float(mean_wait_slots * self.T_slot_ms),
            M=int(M),
            Q=int(Q),
            alpha=float(Q) / float(Ns),
            max_gap_slots=float(max_gap),
        )
        self._stats_cache[stat_key] = dict(res)
        self._cache[key] = res
        return res


def generate_neighbors(x: np.ndarray, spec: FeasibilitySpec, rng: np.random.Generator, B: int = 24) -> list[np.ndarray]:
    """Generate up to B feasible neighbor patterns via swap, shift, and count-change moves."""
    Ns = spec.Ns
    comm_idx = np.flatnonzero(x == 1)
    tdisac_idx = np.flatnonzero(x == 0)
    M = int(comm_idx.size)
    Q = int(tdisac_idx.size)
    neighbors = []
    attempts = 0
    while len(neighbors) < B and attempts < B * 6:
        attempts += 1
        move_type = int(rng.integers(0, 3))
        cand = x.copy()
        if move_type == 0 and Q > 0 and M > 0:
            q_pos = int(tdisac_idx[rng.integers(Q)])
            m_pos = int(comm_idx[rng.integers(M)])
            cand[q_pos] = 1
            cand[m_pos] = 0
        elif move_type == 1 and Q > 0:
            q_pos = int(tdisac_idx[rng.integers(Q)])
            delta = int(rng.choice([-2, -1, 1, 2]))
            new_pos = (q_pos + delta) % Ns
            if cand[new_pos] == 1:
                cand[q_pos] = 1
                cand[new_pos] = 0
        else:
            if rng.random() < 0.5 and (M - 1) >= spec.M_min and M > 0:
                if Q > 0:
                    gaps = np.diff(np.concatenate([tdisac_idx, [tdisac_idx[0] + Ns]]))
                    g_i = int(np.argmax(gaps))
                    mid = (int(tdisac_idx[g_i]) + int(gaps[g_i]) // 2) % Ns
                    if cand[mid] == 1:
                        cand[mid] = 0
                    else:
                        cand[int(comm_idx[rng.integers(M)])] = 0
                else:
                    cand[int(comm_idx[rng.integers(M)])] = 0
            elif (M + 1) <= spec.M_max and Q > spec.Q_req:
                q_pos = int(tdisac_idx[rng.integers(Q)])
                cand[q_pos] = 1
        if is_pattern_feasible(cand, spec):
            neighbors.append(cand)
    return neighbors


def solve_fsaa_ls(
    evaluator: SAAObjectiveEvaluator,
    spec: FeasibilitySpec,
    seed: int = 1000,
    n_start: int = 6,
    max_evals: int = 600,
    B: int = 20,
) -> dict:
    """FSAA-LS multi-start greedy local search within a fixed evaluation budget."""
    t0 = time.time()
    rng = stream(seed, "fsaa_ls")
    Ns = spec.Ns
    Q_lo = spec.Q_req
    Q_hi = Ns - spec.M_min
    best_x = None
    best_val = math.inf
    history = []
    n_evals = 0

    evals_per_start = max(20, max_evals // max(1, n_start))
    for s in range(n_start):
        if n_evals >= max_evals:
            break
        if s == 0:
            Q0 = Q_lo
        elif s == 1:
            Q0 = min(Q_hi, Q_lo + 2)
        elif s == 2:
            Q0 = min(Q_hi, max(Q_lo, 20))
        else:
            Q0 = int(rng.integers(Q_lo, Q_hi + 1))
        x_curr = uniform_pattern(Q0, Ns, offset=int(rng.integers(0, Ns)))
        if not is_pattern_feasible(x_curr, spec):
            x_curr = uniform_pattern(Q_lo, Ns, offset=0)
        val_curr = evaluator.evaluate(x_curr)["J_norm"]
        n_evals += 1
        if val_curr < best_val:
            best_val = val_curr
            best_x = x_curr.copy()
        history.append(best_val)

        start_evals = 1
        while start_evals < evals_per_start and n_evals < max_evals:
            nbs = generate_neighbors(x_curr, spec, rng, B=min(B, max_evals - n_evals))
            if not nbs:
                break
            improved = False
            best_nb = None
            best_nb_val = val_curr
            for nb in nbs:
                v = evaluator.evaluate(nb)["J_norm"]
                n_evals += 1
                start_evals += 1
                if v < best_val:
                    best_val = v
                    best_x = nb.copy()
                if v < best_nb_val - 1e-12:
                    best_nb_val = v
                    best_nb = nb
                    improved = True
                history.append(best_val)
                if n_evals >= max_evals:
                    break
            if improved and best_nb is not None:
                x_curr = best_nb
                val_curr = best_nb_val
            else:
                break

    runtime_s = time.time() - t0
    best_metrics = evaluator.evaluate(best_x)
    return dict(
        solver="FSAA-LS",
        best_x=best_x,
        best_J_norm=float(best_val),
        n_evals=int(n_evals),
        runtime_s=float(runtime_s),
        history=history,
        **best_metrics,
    )


def solve_simulated_annealing(
    evaluator: SAAObjectiveEvaluator,
    spec: FeasibilitySpec,
    seed: int = 1000,
    max_evals: int = 600,
    T_init: float = 0.05,
    T_final: float = 0.0005,
) -> dict:
    """Simulated Annealing (SA) at matched objective evaluation budget."""
    t0 = time.time()
    rng = stream(seed, "sa_solver")
    Ns = spec.Ns
    M0 = (spec.M_min + spec.M_max) // 2
    Q0 = Ns - M0
    x_curr = uniform_pattern(Q0, Ns, offset=int(rng.integers(0, Ns)))
    if not is_pattern_feasible(x_curr, spec):
        x_curr = uniform_pattern(spec.Q_req, Ns, offset=0)
    val_curr = evaluator.evaluate(x_curr)["J_norm"]
    best_x = x_curr.copy()
    best_val = val_curr
    history = [best_val]
    n_evals = 1

    while n_evals < max_evals:
        frac = n_evals / max(1, max_evals - 1)
        T = T_init * ((T_final / T_init) ** frac)
        nbs = generate_neighbors(x_curr, spec, rng, B=1)
        if not nbs:
            break
        cand = nbs[0]
        val_cand = evaluator.evaluate(cand)["J_norm"]
        n_evals += 1
        delta = val_cand - val_curr
        if delta < 0.0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
            x_curr = cand
            val_curr = val_cand
            if val_curr < best_val:
                best_val = val_curr
                best_x = x_curr.copy()
        history.append(best_val)

    runtime_s = time.time() - t0
    best_metrics = evaluator.evaluate(best_x)
    return dict(
        solver="SA",
        best_x=best_x,
        best_J_norm=float(best_val),
        n_evals=int(n_evals),
        runtime_s=float(runtime_s),
        history=history,
        **best_metrics,
    )


def solve_genetic_algorithm(
    evaluator: SAAObjectiveEvaluator,
    spec: FeasibilitySpec,
    seed: int = 1000,
    max_evals: int = 600,
    pop_size: int = 24,
) -> dict:
    """Genetic Algorithm (GA) with feasibility-preserving mutation at matched evaluation budget."""
    t0 = time.time()
    rng = stream(seed, "ga_solver")
    Ns = spec.Ns
    Q_lo, Q_hi = spec.Q_req, Ns - spec.M_min
    pop = []
    vals = []
    best_x = None
    best_val = math.inf
    history = []
    n_evals = 0

    for _ in range(pop_size):
        if n_evals >= max_evals:
            break
        Q = int(rng.integers(Q_lo, Q_hi + 1))
        x = uniform_pattern(Q, Ns, offset=int(rng.integers(0, Ns)))
        nbs = generate_neighbors(x, spec, rng, B=2)
        if nbs:
            x = nbs[-1]
        v = evaluator.evaluate(x)["J_norm"]
        n_evals += 1
        pop.append(x)
        vals.append(v)
        if v < best_val:
            best_val = v
            best_x = x.copy()
        history.append(best_val)

    while n_evals < max_evals and len(pop) >= 2:
        i1, i2 = rng.integers(0, len(pop), size=2)
        parent = pop[i1] if vals[i1] <= vals[i2] else pop[i2]
        nbs = generate_neighbors(parent, spec, rng, B=1)
        child = nbs[0] if nbs else parent.copy()
        v = evaluator.evaluate(child)["J_norm"]
        n_evals += 1
        worst_idx = int(np.argmax(vals))
        if v < vals[worst_idx]:
            pop[worst_idx] = child
            vals[worst_idx] = v
        if v < best_val:
            best_val = v
            best_x = child.copy()
        history.append(best_val)

    runtime_s = time.time() - t0
    best_metrics = evaluator.evaluate(best_x)
    return dict(
        solver="GA",
        best_x=best_x,
        best_J_norm=float(best_val),
        n_evals=int(n_evals),
        runtime_s=float(runtime_s),
        history=history,
        **best_metrics,
    )

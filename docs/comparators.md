# Comparator Baseline Specifications (`NR-Std`, `CooSPS`, `Geo-SPS`)

All four comparator baselines share the exact same physical channel, mobility trace (`build_full_trace`), and common random number (CRN) streams per seed as `PA-SPS`. The sole NR baseline is `NR-Std`.

## NR-Std
- **Code Functions:** `baselines/nr_std.py:select_from_pool (use_3gpp=False); sim/engine.py:Simulation.step`
- **Information Used:** Own sensing window over K_sense=10 superframes (1000 ms): binary busy bitmap sim.busy (decoded/in-range RSSI > theta_busy within R_SL=320 m). No neighbour reports, no position.
- **Candidate-Set Formation:** Exclude all resources in sim.sps_pool marked busy at least once over last K_sense=10 superframes (cand = pool & ~local_window_any(i)). RSRP/RSSI exclusion threshold theta_busy = -90 dBm (parity-checked vs -94 dBm). No 20% minimum-candidate floor and no +3 dB relaxation in headline NR-Std.
- **Selection Rule:** Uniform random draw among all surviving candidates (cidx[mac_rng.integers(cidx.size)]). Returns -1 (drop/re-keep) if cidx is empty.
- **Retention & Reselection:** 3GPP Mode 2 SPS counter C_resel drawn uniformly from [C_min, C_max] = [5, 15] superframes (T_SF=100 ms); upon expiry, retain current resource with probability P_keep = 0.8 (p_re = 1 - P_keep = 0.2; parity-checked vs p_re = 0.1).
- **Resource Pool:** Unmatched default: M=100 slots (all slots, G=2->200 or G=5->500 resources). Matched-budget Q5: M=95 slots (same 5-slot TD-ISAC mask as PA-SPS Q=5; SPS=186/465, DS=4/10). Matched-budget Q10: M=90 slots (SPS=176/441, DS=4/9).
- **Source Paper vs. Adapted:** Taken from 3GPP TS 38.214 / Molina-Masegosa et al. (IEEE TVT 2019) Mode 2 sensing-based SPS. Adapted: omits the 20% candidate-floor +3 dB relaxation loop in headline NR-Std (manuscript Eqs. 24-25 form; 3GPP 20% floor code exists only for validation in Molina 5 km audit).
- **Parity Grid & Frozen Final Values:** Parity grid (baseline_parity_dev.csv, N=60, 10 dev seeds 900000-900009): p_re in {0.10, 0.20} x theta_busy in {-90, -94} dBm. Max PDR delta across grid <= 0.008 (V0) / <= 0.005 (V2). Frozen final values: p_re=0.20 (P_keep=0.8), theta_busy=-90 dBm.

## CooSPS (20%-floor)
- **Code Functions:** `baselines/coosps.py:select (method=='CooSPS-20pct'); sim/engine.py:Simulation.step`
- **Information Used:** Own sensing bitmap over K_sense=10 superframes PLUS 1-hop decoded neighbour exclusion bitmaps (sim.excl_snap[k][senders]) received via SCI over K_sense=10 superframes (2-hop cooperative occupancy union). No position.
- **Candidate-Set Formation:** cand_own = pool & ~own; cand = cand_own & ~coop. Enforces 3GPP Mode 2(a) Sec. 8.1.4 minimum candidate floor min_cands = ceil(0.20 * |sps_pool|). If |cand| < min_cands, keeps all strictly 2-hop-free candidates and tops up from (cand_own & coop) by lowest local mean RSSI (sim.local_mean_rssi_all) until |cand| = min_cands (or falls back to cand_own if |cand_own| <= min_cands).
- **Selection Rule:** Uniform random draw among the resulting candidate set cidx.
- **Retention & Reselection:** Same Mode 2 SPS retention as NR-Std: C_resel ~ U[5, 15] superframes, P_keep = 0.8 (p_re = 0.2).
- **Resource Pool:** Same as NR-Std (M=100 unmatched; M=95 in matched_budget_Q5; M=90 in matched_budget_Q10).
- **Source Paper vs. Adapted:** Taken from Nikooroo et al. (MedComNet 2024) Sec. III cooperative SCI exclusion forwarding. Adapted: adds explicit 20% minimum-candidate floor with lowest-RSSI relaxation of cooperative-only exclusions to prevent high-density herding collapse.
- **Parity Grid & Frozen Final Values:** Inherits frozen NR-Std sensing/retention parameters (theta_busy=-90 dBm, P_keep=0.8, K_sense=10) + fixed 20% candidate floor (ceil(0.20*|pool|)).

## CooSPS (no-floor)
- **Code Functions:** `baselines/coosps.py:select (method=='CooSPS'); sim/engine.py:Simulation.step`
- **Information Used:** Identical to CooSPS (20%-floor): own K_sense=10 sensing bitmap + 1-hop decoded neighbour exclusion bitmaps (2-hop occupancy union).
- **Candidate-Set Formation:** cand_own = pool & ~own; cand = cand_own & ~coop. No 20% floor and no RSSI relaxation; falls back to cand_own ONLY if cand is completely empty (|cand| == 0, rule A-COO-3).
- **Selection Rule:** Uniform random draw among surviving candidates in cand (or cand_own on empty fallback).
- **Retention & Reselection:** Same Mode 2 SPS retention as NR-Std: C_resel ~ U[5, 15] superframes, P_keep = 0.8 (p_re = 0.2).
- **Resource Pool:** Same as NR-Std (M=100 unmatched; M=95 in matched_budget_Q5; M=90 in matched_budget_Q10).
- **Source Paper vs. Adapted:** Strict unrelaxed reading of Nikooroo et al. (MedComNet 2024) Sec. III without 20% floor; exhibits cooperative over-exclusion / herding collapse at high density.
- **Parity Grid & Frozen Final Values:** Inherits frozen NR-Std sensing/retention parameters (theta_busy=-90 dBm, P_keep=0.8, K_sense=10); floor = 0 (fallback only at |cand|=0).

## Geo-SPS
- **Code Functions:** `baselines/geosps.py:select, vote_pos_index, pi_to_slot_block, random_window_center, update_decoded_pis`
- **Information Used:** Own GNSS position & velocity + decoded neighbour positions, velocities, and PosIndex values (sim.geo_rx_pi) from beacons received within max(K_sense, 20) superframes (2000 ms). No RSSI sensing exclusion.
- **Candidate-Set Formation:** No RSSI exclusion. Projects own and heard neighbour positions to end of superframe, orders preceding vehicles within min(max(R_SL, 350 m), 0.48*L), and runs distance-weighted PosIndex voting (Eq. 4: weight = mu + eta * d_lon, mu=10.0, eta=0.1) to update own PosIndex pi in {0..N_pool-1}.
- **Selection Rule:** Deterministic bijective mapping pi_to_slot_block(tx_pi, sf_count, n_pos) -> (slot, subchannel group) during normal transmissions. Every W_target ~ U[5, 15] transmissions, shifts to a random-window transmission tx_pi = (PR(pi) + U[-M_win, +M_win]) mod N_pool with M_win=5 slots to break persistent hidden-node collisions.
- **Retention & Reselection:** Re-evaluates PosIndex via voting every superframe; triggers random-window hop every W_target ~ U[W_MIN=5, W_MAX=15] transmissions (independent of P_keep).
- **Resource Pool:** Bijective grid over sim.sps_pool (M=100 unmatched; M=95 in matched_budget_Q5; M=90 in matched_budget_Q10; n_pos = G subchannel groups).
- **Source Paper vs. Adapted:** Taken from Molina-Masegosa et al. (IEEE TVT 2019) PosIndex voting (Eq. 4), bijective slot-block map, and random window PR (Eq. 9). Adapted: extended to 2D intersection via unfolded_perimeter coordinate and to masked TD-ISAC pools via allowed_slots indexing.
- **Parity Grid & Frozen Final Values:** Parity grid (baseline_parity_dev.csv, N=60, 10 dev seeds 900000-900009): M_win in {3, 5, 8} x (mu, eta) in {(10, 0.1), (5, 0.2)}. Max PDR delta <= 0.004 (V0) / <= 0.003 (V2). Frozen final values: M_win=5, mu=10.0, eta=0.1, W_MIN=5, W_MAX=15.

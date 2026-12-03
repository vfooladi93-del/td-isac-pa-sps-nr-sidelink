# Exact Code-Level Definition of Fallback and No-Fallback (`VT-2026-04037`)

*Source of truth: `sim/pa_sps.py` (`select_from_pool`, lines 251–328; `srr_rho`, lines 81–125) and `sim/engine.py` (`_elect`, lines 1066–1103).*

## 1. Exact Code-Level Mechanism

### A. When `AnchorFail` Is Declared

In `sim/pa_sps.py:select_from_pool()`:

* `nmiss_lim = pa["N_miss"] * sim.Tsf` (with frozen `N_miss = 1`, `T_SF = 100.0 ms`, so `nmiss_lim = 100.0 ms`).

* `sim.last_report[i, sec]` stores the timestamp (ms) of the most recent anchor broadcast received by vehicle `i` for section `sec`.

* Under frozen `fallback_scope == "per_section"` (`stage1/gate8_common.py:FROZEN_PASPS_PARAMS`):

  * `all_sec_fail = bool(np.all((t0 - sim.last_report[i]) >= nmiss_lim))`

  * `fail = all_sec_fail` (if `fallback_scope == "own_section"`, `fail = (t0 - sim.last_report[i, own_sec]) >= nmiss_lim`).

* Additionally, when `fail` is False, `srr_rho(sim, i, own_xy, cidx, t0, use_stale=False)` filters out any SRR entry with age `(t0 - ts) > T_stale_sf * sim.Tsf` (`T_stale_sf = 1`, i.e., `100.0 ms`). If `nrec == 0` fresh entries remain (`fb_scope == "per_section"`), fallback also triggers (`sim/pa_sps.py:308–312`).

### B. What Happens Under Normal `PA-SPS` (Fallback Active, `fail == True` or `nrec == 0`)

* **Stage-1 RSSI exclusion:** **KEPT** (`excl = sim.local_window_any(i); cand = pool_mask & ~excl`).

* **PHY term (`phi`):** **KEPT** (`phi = phi_proxy(sim, i, own_xy, cidx, t0)`).

* **CBR term (`cbr`):** **KEPT** (`cbr = cbr_score(sim, i, cidx)`).

* **SRR occupancy term (`rho`):** **Discarded / zeroed** (`rho = np.zeros(cidx.size)`), and `w_occ` is set to **`0.0`**, renormalizing `(w_phy, w_cbr)` to `(wp0, wc0) = (w_phy / (w_phy + w_cbr), w_cbr / (w_phy + w_cbr))`.

* **When fallback ends:** Immediately on the first superframe after anchor broadcasts resume and vehicle `i` receives a fresh anchor report (`t0 - sim.last_report[i, sec] < nmiss_lim` and `nrec > 0` fresh SRR entries within `T_stale_sf * T_SF`).

### C. What Happens Under `No-Fallback` (`sim.method == "No-Fallback"`, `no_fb = True`)

* **Stage-1 RSSI exclusion:** **KEPT** (identical to `PA-SPS`).

* **PHY (`phi`) and CBR (`cbr`):** **KEPT** (identical to `PA-SPS`).

* **Weights `(w_phy, w_cbr, w_occ)`:** **KEPT intact** (`w_occ` is NOT reverted to `0.0`).

* **SRR entries older than `T_stale`:** **RETAINED** via `srr_rho(..., use_stale=True)`.

* **Key clarification:** `No-Fallback` is an **ablation of SRR entry expiry and `w_occ -> 0` reversion**, NOT the normal SRR operating rule.

## 2. Exact Coverage of the 18 Final Fallback Cells (`fallback_grid_final.csv`, 20 Seeds `7000–7019`)

* **Environments:** `V0` (`6` cells) and `V2_G5_bg060` (`12` cells: full `w_occ in {0.1, 0.2, 0.3, 0.4} x N in {40, 60, 80}` grid).

* **Outage types covered in final 18 cells:** `all_down` (`17` cells) and `corrupted_stale` (`1` cell: `C08_V0_corrupt_w040`). (`half_down` was tested in the 24-cell dev grid `fallback_grid_dev.csv` `C07`, not in the 18-cell final grid.)

* **Outage lengths covered in final 18 cells:** `30 SF` (`17` cells) and `10 SF` (`1` cell: `C05_V0_len10_w040`). (`60 SF` was in dev grid `C06`.)

* **Churn / `T_SPS` covered in final 18 cells:** `(p_re=0.10, T_SPS=10)` (`17` cells) and `(p_re=0.50, T_SPS=5)` (`1` cell: `C16_V0_churn050_T5_w040`). (`p_re=0.30` was in dev grid `C15`.)

* **Speeds covered in final 18 cells:** Standard highway `[90, 130] km/h` across all 18 final cells (`30, 70, 140 km/h` fixed speeds were in dev grid `C18–C20`).

* **Weights (`w_occ`) covered in final 18 cells:** `0.10` (Table III frozen weight, `5` cells), `0.20` (`3` cells), `0.30` (`3` cells), `0.40` (original-paper weight, `7` cells).

* **Densities (`N`) & `Q` covered in final 18 cells:** `N in {40, 60, 80}`, `Q = 5` (`17` cells) and `Q = 10` (`1` cell: `C23_V0_Q10_w010_origW3`).
# Files, Tables, and Figures Affected by the `80_slots_1120` Pool Bug

## Root Cause Summary

In `sim/engine.py`, the legacy `pool_mode == "80_slots_1120"` branch stripped `10` TD-ISAC slots from baselines (`M = 90` communication slots, not `80`), while `PA-SPS` and `PA-SPS-nSRR` retained their own `Q` (`M = 100 - Q`). Consequently:

* **Baselines (`NR-Std`, `CooSPS (20%-floor)`, `CooSPS (no-floor)`, `Geo-SPS`)** received **`M = 90`** communication slots (`180` resources for `G=2`; `450` for `G=5`).

* **`PA-SPS (Q=10)`** received **`M = 90`** communication slots — **exact matched budget with baselines**.

* **`PA-SPS (Q=5)` and `PA-SPS-nSRR (Q=5)`** received **`M = 95`** communication slots — **5 more slots than baselines (`INVALID` for an equal-pool comparison)**.

* **`Fixed-Split (Q=20)`** received **`M = 80`** communication slots — **10 fewer slots than baselines (`INVALID` for an equal-pool comparison)**.

Per-seed verification (`matched_budget_old80_audit.csv`, 30 `(env, N, method)` cells × 20 seeds `7000-7019`) confirms **`0.0` (`< 1e-12`) difference** between legacy `80_slots_1120` baseline/`PA-SPS (Q=10)` rows and the new explicit `matched_budget_Q10` (`M=90`) mode. Legacy files are preserved unmodified in the archive; all matched-budget reporting must use the replacement 50-seed CSVs (`plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv`).

## File-by-File Inventory & Verdict

| Archive File | Paper Table / Figure Mapping | Total `80_slots_1120` Rows | Valid Subset (`M=90, Q=10` only) | Invalid Subset (`M!=90` or mixed `Q`) | Action / Replacement | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `README_DATA_MAP.md` | Archive data map documentation | 10 mentions | Updated with deprecation notice | Legacy `Q=5` equal-80 claims retired | Points to `matched_budget_Q5` / `matched_budget_Q10` | 
| `crossover_points.csv` | Revision crossover table (`80_slots_1120` rows, `N={20,60,100}`) | 60 | **VALID (`M=90, Q=10` only)**: 30 rows (`PA-SPS (Q=10)` vs baselines) | **INVALID**: 30 rows (`PA-SPS (Q=5)` / `Q!=10` vs baselines) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `e1_paired_cis_all_envs.csv` | Gate 9 E1 paired CIs / Supplement equal-pool contrasts | 288 | Metadata only (documents legacy `80_slots_1120` files) | None (do not use for `Q=5` equal-pool claims) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `e1_raw_G2_Headline_equal80_10seeds.csv` | Gate 9 E1 raw (`G=2` headline, 10 seeds `2000-2009`) | 540 | **VALID (`M=90, Q=10` only)**: 360 rows (baselines + `PA-SPS (Q=10)`) | **INVALID**: 180 rows (`PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)`, `Fixed-Split (Q=20)`) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `e1_raw_secondary_envs_5seeds.csv` | Gate 9 E1 raw (`G=1, G=2 FixedAbs, G=5`, 5 seeds `2000-2004`) | 810 | **VALID (`M=90, Q=10` only)**: 540 rows (baselines + `PA-SPS (Q=10)`) | **INVALID**: 270 rows (`PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)`, `Fixed-Split (Q=20)`) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `e1_summary_all_envs.csv` | Gate 9 E1 summary / Supplement three-pool table (`G=1, 2, 5`) | 216 | **VALID (`M=90, Q=10` only)**: 144 rows (baselines + `PA-SPS (Q=10)`) | **INVALID**: 72 rows (`PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)`, `Fixed-Split (Q=20)`) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `e2_regime_map_all_envs.csv` | Gate 9 E2 regime map (equal-pool rows) | 144 | Metadata only (documents legacy `80_slots_1120` files) | None (do not use for `Q=5` equal-pool claims) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `fig02_pool_comparison_g2.csv` | Supplement Fig. 2 three-pool comparison (`G=2`) | 54 | **VALID (`M=90, Q=10` only)**: 36 rows (baselines + `PA-SPS (Q=10)`) | **INVALID**: 18 rows (`PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)`, `Fixed-Split (Q=20)`) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `plot_data_n_sweep.csv` | Revision N-sweep `80_slots_1120` rows (`V0`, `V2_G5_bg060`, `N={20,60,100}`, 20 seeds) | 42 | **VALID (`M=90, Q=10` only)**: 30 rows (baselines + `PA-SPS (Q=10)`) | **INVALID**: 12 rows (`PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)`, `Fixed-Split (Q=20)`) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 
| `run_manifest.csv` | Archive metadata manifest | 15 | Metadata only (documents legacy `80_slots_1120` files) | None (do not use for `Q=5` equal-pool claims) | Use `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `regime_map_wtl_matched_budget.csv` | 

## Replacement Files (50 Fresh Seeds `7000-7049`, `V0` and `V2_G5_bg060`)

* `plot_data_matched_budget.csv` (`330` rows): 50-seed means and 95% bootstrap CIs for `matched_budget_Q5` (`M=95`, 6 methods) and `matched_budget_Q10` (`M=90`, 5 methods) across all 15 `N` values of `V0` and `V2_G5_bg060`, with full non-NaN `cbr_mean` and `nr_std_cbr_mean`.

* `crossover_points_matched_budget.csv` (`48` rows): Bootstrap 95% CIs on `N*` for PDR, HN, and PIR95 for `PA-SPS (Q=5)` in `matched_budget_Q5` and `PA-SPS (Q=10)` in `matched_budget_Q10` against all 4 baselines.

* `regime_map_wtl_matched_budget.csv` (`720` rows): Paired 95% bootstrap CI Win/Tie/Loss (`W`/`T`/`L`) map per `N`, metric, baseline, and `Q`.

* `matched_budget_old80_audit.csv` (`42` rows): Exact per-seed verification (`max_abs_diff < 1e-12`) proving all 30 legacy `80_slots_1120` baseline/`PA-SPS (Q=10)` cells match `matched_budget_Q10` and marking all 12 `PA-SPS (Q=5)`/`PA-SPS-nSRR (Q=5)` cells as `INVALID_FOR_EQUAL_POOL_COMPARISON`.
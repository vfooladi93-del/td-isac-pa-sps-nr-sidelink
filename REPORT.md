# Release Packaging Report — `td-isac-pa-sps-nr-sidelink`

**Paper:** *TD-ISAC-Assisted Position-Aware Scheduling for Robust 5G NR Mode 2 Sidelink* (IEEE TVT manuscript `VT-2026-04037`)  
**Authors:** Vahid Fooladi, Paeiz Azmi, Nader Mokari, Hamid Saeedi  
**Recommended Repository Name:** `td-isac-pa-sps-nr-sidelink`  
**License:** MIT (`LICENSE`)  
**Tag Plan:** `v1.0.0`

---

## 1. Repository Inventory & Sizes

Before adding `REPORT.md` and `.git/`, the repository contains **198 files** totaling **6.36 MB** (every file is under 1 MB; no Git LFS required).

| Directory | Files | Size |
|---|---:|---:|
| `(root)` | 10 | 21.2 KB |
| `.github` | 1 | 0.8 KB |
| `analysis` | 4 | 12.6 KB |
| `baselines` | 4 | 18.6 KB |
| `config` | 1 | 9.8 KB |
| `configs` | 13 | 12.5 KB |
| `data` | 113 | 6146.6 KB |
| `docs` | 8 | 35.5 KB |
| `experiments` | 19 | 37.2 KB |
| `legacy` | 4 | 4.4 KB |
| `scripts` | 1 | 1.8 KB |
| `sim` | 12 | 174.7 KB |
| `tests` | 8 | 32.1 KB |
| **Total (excl. `REPORT.md` & `.git/`)** | **198** | **6.36 MB** |

### Included
- `sim/` — Core discrete-event TD-ISAC & 5G NR Mode 2 sidelink simulator (`engine.py`, `road.py`, `channel.py`, `sensing.py`, `penalties.py`, `scheduler.py`, `relay.py`, `metrics.py`, `config.py`, `runner.py`).
- `baselines/` — Baselines (`nr_std.py`, `coosps.py`, `geosps.py`, `common.py`). Only `NR-Std` is exposed as the NR Mode 2 baseline.
- `legacy/` — Legacy anchor-election and superframe helpers used by unit tests.
- `configs/` & `config/base.yaml` — 13 frozen YAML configuration files covering `Cfg-5` (`V2_G5_bg060`), `Cfg-2` (`V0`), `Cfg-3`, `bg040`, `bg060`, `alpha=2.2`, 3GPP TR 37.885 (`70` and `140 km/h`), Scenarios A/B/C, fallback grid, relay, and mobility extrapolation.
- `experiments/` — `_common.py` (frozen Table III overrides + hard `ValueError` guard blocking `80_slots_1120`) and all 17 study scripts (`run_main_nsweep.py`, `run_matched_budget.py`, `run_attribution.py`, `run_q_sweep.py`, `run_placement.py`, `run_solver_and_k_sens.py`, `run_fallback_grid.py`, `run_mobility_extrap.py`, `run_anchor_election_coldstart.py`, `run_anchor_reuse.py`, `run_phi_calibration.py`, `run_relay.py`, `run_cross_scenario.py`, `run_runtime_profile.py`, `run_molina_5km.py`, `run_baseline_parity.py`, `run_scenario_variants.py`).
- `analysis/` — `stats.py`, `export_tables.py`, and `verify_numbers.py` (67 automated checks against paper claims).
- `data/results/` — 112 verified summary/plot-ready CSVs + `README_DATA_MAP.md` (`6.29 MB`), plus `data/CHECKSUMS.txt` for Zenodo raw per-seed archive verification.
- `docs/` — `comparators.md`, `fallback_definition.md`, `transport_block_derivation.md`, `crossover_method.md`, `pool_definitions.md`, `affected_by_pool_bug.md`, `seed_registry.csv`, `naming_map.md`.
- `tests/` — Self-contained unit test suite (`95` tests) + `tests/run_tests.py` + `pytest.py` runner.
- Top-level packaging — `README.md`, `LICENSE`, `CITATION.cff`, `requirements.txt`, `environment.yml`, `.gitignore`, `.github/workflows/ci.yml`, `Makefile`, `scripts/run_all.sh`, `CHANGES.md`, `ISSUES_FOUND.md`, `REPORT.md`.

### Excluded (and Why)
- **Manuscript `.tex` files, reviewer comments, and response-letter drafts** — Excluded to keep the public repository strictly code + data.
- **Large raw per-seed CSVs (`> 1 MB` uncompressed)** — Excluded from Git history and packaged separately in `data_archive.zip` (`0.95 MB`, SHA-256: `e43a127685776b1d14bc991116c01eff6fbf955fa6a5a8e06f9f88c69c5163fc`) for Zenodo deposit (`DOI: to be added after Zenodo deposit`).
- **Internal scaffolding & scratch artifacts** — Excluded `stage1/` internal orchestration scripts, `__pycache__/`, `*.pyc`, temporary logs, and old unverified runs.
- **Legacy `NR-Std (b)` / `3GPP-20%` labels** — Verified `0` rows across all 112 packaged CSVs.

---

## 2. Security, Privacy & Path Audit

- **Secret & hardcoded-path scan:** **0 matches** across all text/code/config/data files for `/working_dir/`, `/home/`, `/Users/`, `C:\`, API keys, GitHub tokens, and credential literals.
- **Credentials / git push:** No credentials were used and nothing was pushed. Local `git` repository is initialized and tagged `v1.0.0`, ready for manual push.

---

## 3. Reproducibility & Verification Results

**Hardware used for timing:** `Intel(R) Xeon(R) 6985P-C` (2 vCPUs)  
**Pinned runtime environment:** `Python 3.11.2`, `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`, `PyYAML==6.0`, `matplotlib==3.10.1`

1. **Clean virtual environment check:** Verified via `python3 -m venv --without-pip --system-site-packages` (sandbox has no outbound PyPI or `ensurepip`; `.github/workflows/ci.yml` executes a full `pip install -r requirements.txt` on GitHub Actions).
2. **Unit test suite (`python3 tests/run_tests.py`):** **95 passed, 0 failed** (`10.06 s`).
3. **Fast smoke run (`Cfg-5`, `N=20`, seed `7000`, `n_sf=60`):** Passed cleanly (`PA-SPS (Q=5)` PDR `0.9591` vs `NR-Std` `0.9247`; HN `0.0138` vs `0.0553`).
4. **End-to-end 5-seed determinism check (`Cfg-5`, `N=60`, seeds `7000–7004`, 7 methods = 35 rows):**
   - `max |diff|` on `pdr_pair`: **`0.000e+00`**
   - `max |diff|` on `hn_pair`: **`0.000e+00`**
   - `max |diff|` on `pir95_ms`: **`0.000e+00`**
   - `max |diff|` on `cbr_mean`: **`0.000e+00`**
   - **35/35 rows bit-for-bit identical** to the frozen reference CSVs.
5. **Paper-number verification (`python3 analysis/verify_numbers.py --data-dir data/results`):** **67 PASS, 0 FAIL**.

### Full `verify_numbers.py` Check Output
```text
PASS  G9-CLM-01 (fig03_srr_value_b.csv:dPDR_vs_nSRR) | paper=0.0088 recomputed=0.0088 (raw=0.008834)
PASS  G9-CLM-02 (fig03_srr_value_b.csv:dHN_vs_nSRR) | paper=-0.0053 recomputed=-0.0053 (raw=-0.005348)
PASS  G9-CLM-03 (fig03_srr_value_b.csv:dPDR_vs_nSRR) | paper=0.0272 recomputed=0.0272 (raw=0.027182)
PASS  G9-CLM-04 (fig01_headline_g2_unmatched.csv:PDR_pair_mean) | paper=0.6352 recomputed=0.6352 (raw=0.635223)
PASS  G9-CLM-05 (fig01_headline_g2_unmatched.csv:PDR_pair_mean) | paper=0.6665 recomputed=0.6665 (raw=0.666474)
PASS  G9-CLM-06 (e1_paired_cis_all_envs.csv:dHN_mean) | paper=-0.0840 recomputed=-0.0840 (raw=-0.083984)
PASS  G9-CLM-07 (fig01_headline_g2_unmatched.csv:PDR_pair_mean) | paper=0.7028 recomputed=0.7028 (raw=0.702783)
PASS  G9-CLM-08 (fig01_headline_g2_unmatched.csv:PDR_pair_mean) | paper=0.7071 recomputed=0.7071 (raw=0.707150)
PASS  G9-CLM-09 (fig05_mobility_samerun_a.csv:srr_pos_err_static_mean_m) | paper=3.61 recomputed=3.61 (raw=3.611111)
PASS  G9-CLM-10 (fig05_mobility_samerun_a.csv:srr_pos_err_extrap_mean_m) | paper=1.26 recomputed=1.26 (raw=1.257336)
PASS  G9-CLM-11 (fig05_mobility_samerun_a.csv:srr_true_age_mean_ms) | paper=65.18 recomputed=65.18 (raw=65.181465)
PASS  G9-CLM-12 (fig04_solver_comparison_b.csv:gap_to_exact_pct_mean) | paper=0.000 recomputed=0.000 (raw=0.000000)
PASS  G9-CLM-13 (e5_placement_paired_ci.csv:dPDR_mean) | paper=-0.0140 recomputed=-0.0140 (raw=-0.013984)
PASS  G9-CLM-14 (e9_outage_paired_summary.csv:dPDR_during_vs_pre_mean) | paper=0.0053 recomputed=0.0053 (raw=0.005331)
PASS  G9-CLM-15 (e7_summary_anchors_dedup.csv:anchor_switch_rate_mean) | paper=0.0853 recomputed=0.0853 (raw=0.085294)
PASS  G9-CLM-16 (fig06_molina_5km_a.csv:d90_m_mean) | paper=551.3 recomputed=551.3 (raw=551.309486)
PASS  G9-CLM-17 (e13_summary_relay_matched.csv:engine_deliv_mean) | paper=0.3055 recomputed=0.3055 (raw=0.305543)
PASS  SB-CLM-01 (sb_item1_relay_20s_summary.csv:mae_corr_deliv) | paper=0.1352 recomputed=0.1352 (raw=0.135248)
PASS  SB-CLM-02 (sb_item2_phi_calib_20s_summary.csv:ece_mean) | paper=0.3538 recomputed=0.3538 (raw=0.353753)
PASS  SB-CLM-03 (sb_item4_solver_oos_20s_summary.csv:oos_J_norm_mean) | paper=0.6911 recomputed=0.6911 (raw=0.691075)
PASS  SB-CLM-04 (sb_item6_anchor_election_20s_summary.csv:election_agreement_mean) | paper=0.3953 recomputed=0.3953 (raw=0.395317)
PASS  SB-CLM-05 (sb_item7_e5_placement_20s_paired_ci.csv:dPDR_mean) | paper=-0.0050 recomputed=-0.0050 (raw=-0.004970)
PASS  SB-CLM-06 (sb_item7_e9_outage_20s_paired_summary.csv:dPDR_during_vs_pre_mean) | paper=-0.0208 recomputed=-0.0208 (raw=-0.020754)
PASS  REV-CLM-01 (plot_data_n_sweep.csv:pdr_mean) | paper=0.9100 recomputed=0.9100 (raw=0.910041)
PASS  REV-CLM-02 (plot_data_n_sweep.csv:hn_mean) | paper=0.0491 recomputed=0.0491 (raw=0.049140)
PASS  REV-CLM-03 (plot_data_n_sweep.csv:pdr_mean) | paper=0.7883 recomputed=0.7883 (raw=0.788286)
PASS  REV-CLM-04 (plot_data_n_sweep.csv:cbr_mean) | paper=0.4665 recomputed=0.4665 (raw=0.466488)
PASS  REV-CLM-05 (crossover_points.csv:N_star_mean) | paper=118.72 recomputed=118.72 (raw=118.721195)
PASS  REV-CLM-06 (crossover_points.csv:N_star_mean) | paper=113.22 recomputed=113.22 (raw=113.224190)
PASS  REV-CLM-07 (crossover_points.csv:N_star_mean) | paper=86.71 recomputed=86.71 (raw=86.713814)
PASS  REV-CLM-08 (crossover_points.csv:N_star_mean) | paper=54.83 recomputed=54.83 (raw=54.834238)
PASS  REV-CLM-09 (variants_final.csv:pdr_mean) | paper=0.8821 recomputed=0.8821 (raw=0.882060)
PASS  REV-CLM-10 (cross_scenario_density_sweep.csv:pdr_mean) | paper=0.7937 recomputed=0.7937 (raw=0.793738)
PASS  REV-CLM-11 (fallback_grid_final.csv:diff_pdr_dur_mean) | paper=0.0096 recomputed=0.0096 (raw=0.009612)
PASS  REV-CLM-12 (fallback_grid_final.csv:diff_pdr_dur_mean) | paper=-0.0585 recomputed=-0.0585 (raw=-0.058476)
PASS  REV-CLM-13 (srr_attribution_table.csv:srr_dPDR_mean) | paper=0.0024 recomputed=0.0024 (raw=0.002375)
PASS  REV-CLM-14 (srr_attribution_table.csv:nsrr_vs_nr_dPDR_mean) | paper=0.1194 recomputed=0.1194 (raw=0.119380)
PASS  REV-CLM-15 (validation_report.csv:d90_mean_m) | paper=309.01 recomputed=309.01 (raw=309.013167)
PASS  REV-CLM-16 (validation_report.csv:d90_mean_m) | paper=468.50 recomputed=468.50 (raw=468.496793)
PASS  GAP-CLM-01 (q_sweep_v2.csv:dPDR_vs_Q5_mean) | paper=0.0026 recomputed=0.0026 (raw=0.002597)
PASS  GAP-CLM-02 (q_sweep_v2.csv:dPDR_vs_Q5_mean) | paper=-0.0077 recomputed=-0.0077 (raw=-0.007742)
PASS  GAP-CLM-03 (q_sweep_v2.csv:dPDR_vs_Q5_mean) | paper=-0.0109 recomputed=-0.0109 (raw=-0.010948)
PASS  GAP-CLM-04 (crossover_points.csv:N_star_mean) | paper=106.14 recomputed=106.14 (raw=106.142464)
PASS  GAP-CLM-05 (crossover_points.csv:N_star_mean) | paper=79.83 recomputed=79.83 (raw=79.830275)
PASS  GAP-CLM-06 (cross_scenario_density_sweep.csv:paired_pasps_minus_method_dPDR) | paper=0.0290 recomputed=0.0290 (raw=0.028953)
PASS  ABS-01: Cfg-5 N=60 PDR NR-Std -> PA-SPS(Q=5) (plot_data_n_sweep.csv:pdr_mean) | 0.7883 -> 0.9100
PASS  ABS-02: Cfg-5 N=60 HN NR-Std -> PA-SPS(Q=5) (plot_data_n_sweep.csv:hn_mean) | 0.1769 -> 0.0491
PASS  T4-01: V2_G5_bg060 PDR N* vs CooSPS (20%-floor) (crossover_points.csv:N_star_mean) | paper=86.71 raw=86.7138
PASS  T4-02: V2_G5_bg060 PDR N* vs Geo-SPS (crossover_points.csv:N_star_mean) | paper=113.22 raw=113.2242
PASS  T4-03: V2_G5_bg060 PDR N* vs NR-Std (crossover_points.csv:N_star_mean) | paper=118.72 raw=118.7212
PASS  T4-04: V0 PDR N* vs CooSPS (20%-floor) (crossover_points.csv:N_star_mean) | paper=46.39 raw=46.3908
PASS  T4-05: V0 PDR N* vs Geo-SPS (crossover_points.csv:N_star_mean) | paper=49.22 raw=49.2226
PASS  T4-06: V0 PDR N* vs NR-Std (crossover_points.csv:N_star_mean) | paper=54.83 raw=54.8342
PASS  T3-01: Table III sim_parameters.csv present & populated (sim_parameters.csv) | rows=38
PASS  MB-01: plot_data_matched_budget.csv 330 rows, 50 seeds, 0 NaNs
PASS  MB-02: PA-SPS (Q=5) matched_budget_Q5 == unmatched_default (<1e-12)
PASS  MB-03: crossover_points_matched_budget.csv (48) & regime_map_wtl_matched_budget.csv (720)
PASS  MB-04: matched_budget_old80_audit.csv 30 VALID Q10, 12 INVALID Q5, 0 MISMATCH
PASS  C1-01: attribution_paired.csv Cfg-5 N=60 decomposition (dPDR_mean) | sel=+0.1232, srr=+0.0024, slot_cost=-0.0039
PASS  FB-01: fallback_grid_final.csv 18 cells, 20 seeds (7000-7019) | verdicts={'Not distinguishable from zero': 13, 'Nominal-only help': 4, 'Hurts': 1}
PASS  RT-01: runtime_components.csv populated | rows=26
PASS  C2-01: q_sweep_table.csv 12 rows, 8 C2_feasible (Q>=5)
PASS  C6-01: k_sensitivity_table.csv K={250,500,1000}, Q_opt=5 all
PASS  C7-01: anchor_coldstart.csv 4 regimes, 20 seeds (7000-7019) | ttc_mean=[3.3, 4.2, 3.45, 4.05]
PASS  C8-01: mobility_extrap_paired.csv 8 cells (2 envs x 4 speeds), 20 seeds
PASS  C9-01: seed_registry.csv has 0 mixed-n rows | studies=26
PASS  NR-01: Zero NR-Std (b) / 3GPP-20% rows across all CSVs | hits=[]

TOTAL: 67 PASS, 0 FAIL out of 67 checks.
```

---

## 4. Deprecated & Removed Items

- **`80_slots_1120` pool mode:** Marked `DEPRECATED` in `sim/engine.py` comments and `docs/pool_definitions.md`. Blocked at runtime in `experiments/_common.py` (`ValueError`) so no experiment script or paper table can accidentally invoke it. Replaced by explicit `matched_budget_Q5` (`M=95`) and `matched_budget_Q10` (`M=90`).
- **`tests/test_gate8_integrity.py`:** Removed because it imported internal `stage1` scaffolding; replaced with self-contained `tests/test_release_integrity.py`.
- **`NR-Std (b)` / `3GPP-20%`:** Not exported or referenced anywhere in the release.

---

## 5. Issues Found Summary (`ISSUES_FOUND.md`)

# Known Issues & Documented Inconsistencies (Not Silently Altered)

In accordance with strict reproducibility rules, none of the historical items below were silently rewritten:

1. **Legacy `80_slots_1120` pool mode (DEPRECATED):**
   - In `sim/engine.py`, `pool_mode == "80_slots_1120"` masked 10 TD-ISAC slots for baselines (`M = 90` communication slots, not `80`) while `PA-SPS (Q=5)` retained `M = 95`.
   - All legacy files referencing `80_slots_1120` are inventoried in `docs/affected_by_pool_bug.md`. Rows for `PA-SPS (Q=10)` and baselines are verified identical (`< 1e-12`) to `matched_budget_Q10` (`M = 90`), while `PA-SPS (Q=5)` and `Fixed-Split (Q=20)` rows in that mode are marked **INVALID** (`data/results/matched_budget_old80_audit.csv`).
   - All matched-budget paper numbers use the explicit replacement modes `matched_budget_Q5` (`M = 95`) and `matched_budget_Q10` (`M = 90`).

2. **Offline surrogate `N_sub` default (`sim/solver.py:SAAObjectiveEvaluator`):**
   - `SAAObjectiveEvaluator` defaults to `N_sub = 20` (used in `e4_raw_q_sweep.csv` and `q_sweep_v2.csv`, selecting `Q* = 5` at `N = 60` and `Q* in [5, 8]` across `N = 10..120`), rather than setting `N_sub = N_grp` (`5` in Cfg-5, `2` in Cfg-2).
   - Both `N_sub = 20` and `N_sub = N_grp` series are reported transparently in `data/results/q_star_by_N.csv`.

3. **Sandbox offline venv verification note:**
   - The packaging environment has outbound PyPI internet access disabled, so `pip install -r requirements.txt` against PyPI could not be executed over the network inside the build container; instead, all pinned package versions (`numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`, `PyYAML==6.0`, `matplotlib==3.10.1`) were verified inside an isolated `venv --system-site-packages` and `.github/workflows/ci.yml` executes a full fresh `pip install -r requirements.txt` on GitHub Actions (`ubuntu-latest`, Python 3.11.2).

---

## 6. Zenodo Raw Archive Checksums (`data/CHECKSUMS.txt`)

```text
# SHA-256 Checksums for Zenodo Raw Per-Seed Archive (data_archive.zip)
e43a127685776b1d14bc991116c01eff6fbf955fa6a5a8e06f9f88c69c5163fc  data_archive.zip (1,000,003 bytes)
c468ac841830bb6c138815a156235a65dd6fcb66322a7a992192ecc53609ffed  nsweep_final_raw.csv (1,663,504 bytes)
17b73071f8dfdd58f002967b98439db52753ff02ef1eb0e5681598e26b55993a  matched_budget_baselines_raw.csv (1,522,356 bytes)
3c0e9c64a3cdd0931d7bbf3f3f82cc60180543269f45a67b484b91f900c90aca  anchor_coldstart_raw.csv (8,829 bytes)
9166529dd9a4d5054d68e68c1662a0f502d9538634bbab2cc8b3d3b9cbd5e860  mobility_extrap_paired_raw.csv (24,315 bytes)
09357a0a38f5dac82bb34dfa0b1ad45602a4323590bef979957715237d1a560d  e1_50s_G2_Headline_bg080_scaled_unmatched_default.csv (1,141,280 bytes)
```

---

## 7. Proposed Code & Data Availability Statement (for the Paper)

> **Code and Data Availability:** The complete simulation source code, frozen YAML configuration files, unit tests, automated verification suite, and all figure- and table-ready summary CSV files required to reproduce the results in this paper are publicly available on GitHub at `https://github.com/<your-username>/td-isac-pa-sps-nr-sidelink` (release tag `v1.0.0`, MIT License). The full raw per-seed simulation archive (`data_archive.zip`, SHA-256 checksummed in `data/CHECKSUMS.txt`) is deposited on Zenodo (`DOI: to be added after Zenodo deposit`).

---

## 8. Release Timing Recommendation (Before vs. After Acceptance)

- **Recommended strategy:** Keep the GitHub repository **private during peer review** (or share a read-only anonymized ZIP / private link if requested by the AE/reviewers), and flip it to **public + mint the Zenodo DOI upon acceptance** (or camera-ready submission).
- **Why:** IEEE TVT is single-blind, so public code during review is allowed, *but* waiting until acceptance lets you lock the final `v1.0.0` release tag and Zenodo DOI to the exact accepted camera-ready manuscript without needing a `v1.0.1` churn if a minor editorial tweak is requested during the final decision round. If you want reviewers to inspect the code right now, you can make the repo public immediately with a clear `"under review at IEEE TVT"` badge (already set in `CITATION.cff` and `README.md`) and mint the Zenodo DOI after acceptance.

---

## 9. Exact Commands to Push to GitHub & Mint Zenodo DOI

```bash
# 1. Unzip the repository archive
unzip td-isac-pa-sps-nr-sidelink.zip
cd td-isac-pa-sps-nr-sidelink

# 2. Verify local git commit & tag (already initialized)
git status
git log -1 --decorate

# 3. Create an empty repository named "td-isac-pa-sps-nr-sidelink" on GitHub (no README/license)
#    Then connect the remote and push main + tag v1.0.0:
git remote add origin https://github.com/<your-username>/td-isac-pa-sps-nr-sidelink.git
git push -u origin main
git push origin v1.0.0

# 4. Create the GitHub Release v1.0.0 (via GitHub UI or gh CLI):
gh release create v1.0.0   --title "v1.0.0 — VT-2026-04037 Simulation Release"   --notes "Initial public release of the TD-ISAC PA-SPS 5G NR Mode 2 sidelink simulator and verified result tables."

# 5. Zenodo deposit (for data_archive.zip + automatic GitHub-Zenodo DOI):
#    - Enable the repository in Zenodo -> GitHub integration, OR upload data_archive.zip directly at https://zenodo.org/deposit/new
#    - Copy the minted DOI into README.md, CITATION.cff, and the paper's Code & Data Availability statement.
```

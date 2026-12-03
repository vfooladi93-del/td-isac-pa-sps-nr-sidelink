# TD-ISAC-Assisted Position-Aware Scheduling for Robust 5G NR Mode 2 Sidelink

Official simulation code, configuration files, verification scripts, and plot-ready result tables for:

> **TD-ISAC-Assisted Position-Aware Scheduling for Robust 5G NR Mode 2 Sidelink**  
> Vahid Fooladi, Paeiz Azmi, Nader Mokari, and Hamid Saeedi  
> *Under review at IEEE Transactions on Vehicular Technology (Manuscript VT-2026-04037)*

## Overview
This repository implements the discrete-event 5G NR Mode 2 sidelink simulator used in the paper:
- **TD-ISAC superframe partitioning** (`sim/superframe.py`, `sim/engine.py`) with `N_s = 100` slots (`T_SF = 100 ms`), explicit `matched_budget_Q5` (`M = 95`), `matched_budget_Q10` (`M = 90`), `unmatched_default`, and `100_slots_1400_notax` pool modes.
- **PA-SPS unified penalty & softmax scheduling** (`sim/pa_sps.py`) combining PHY interference proxy (`phi_proxy`), local CBR (`cbr_score`), and Sidelink Reservation Registry (`srr_rho`) with section anchor election (`sim/anchor.py`, `sim/srr.py`).
- **Offline FSAA-LS slot optimizer** (`sim/solver.py`, Algorithm 1) with CRN SAA evaluation (`K = 500` in-search, `K_final = 1000` out-of-sample) and matched-budget GA / SA comparators.
- **Comparator baselines** (`baselines/nr_std.py`, `baselines/coosps.py`, `baselines/geosps.py`): `NR-Std`, `CooSPS (20%-floor)`, `CooSPS (no-floor)`, and `Geo-SPS`.
- **Dedicated-slot relay queue ranking surrogate** (`sim/relay_queue.py`) and **Molina-Masegosa et al. (IEEE TVT 2019) 5 km validation harness** (`sim/wph_molina2019.py`).

## Repository Structure
```text
td-isac-pa-sps-nr-sidelink/
├── sim/                  # Core simulator engine, channel, road, PA-SPS, FSAA-LS, anchor, SRR, relay
├── baselines/            # NR-Std, CooSPS (20%-floor & no-floor), Geo-SPS
├── legacy/               # Legacy ground-truth election & objective helpers (retained for unit tests)
├── config/base.yaml      # Frozen Table III default parameters loaded by sim/common.py
├── configs/              # Per-configuration YAML files (Cfg-5, Cfg-2, Cfg-3, TR 37.885, Scenarios A/B/C, etc.)
├── experiments/          # 17 modular study scripts (main sweeps, matched-budget, attribution, Q-sweep, etc.)
├── analysis/             # Bootstrap/paired-CI stats, crossover estimator, Holm correction, verify_numbers.py
├── data/results/         # Plot-ready summary CSVs (< 1 MB each, ~6.3 MB total) + README_DATA_MAP.md
├── data/CHECKSUMS.txt    # SHA-256 checksums for the Zenodo raw per-seed archive (data_archive.zip)
├── docs/                 # Comparator spec, transport-block derivation, crossover method, fallback & pool docs
├── tests/                # Unit tests (96 checks) and test runner
├── scripts/run_all.sh    # End-to-end execution targets (smoke, quick, main, all, verify)
├── Makefile              # Make targets: smoke, quick, main, all, verify, test
├── requirements.txt      # Pinned pip dependencies
├── environment.yml       # Pinned conda environment
├── CITATION.cff          # Citation metadata (Zenodo DOI placeholder)
└── LICENSE               # MIT License
```

## Installation
Timing and verification were performed on **Python 3.11.2**, **NumPy 2.1.3**, **Intel Xeon 6985P-C (2 vCPUs)**.

### Option A: `pip` + `venv`
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: `conda`
```bash
conda env create -f environment.yml
conda activate td-isac-pa-sps
```

## Quick Start (< 5 Minutes)
Run the unit tests, a 1-seed smoke simulation of Cfg-5 (`N=20`), and full verification of all paper numbers against `data/results/`:
```bash
make smoke
```
Expected output:
- Unit tests: `95 passed, 0 failed` (~9 s).
- Smoke run (`Cfg-5`, `N=20`, seed `7000`, `n_sf=60`): prints a 7-method summary table with `PA-SPS (Q=5)` PDR > `NR-Std` PDR (~2 s).
- Number verification (`analysis/verify_numbers.py`): `TOTAL: 67 PASS, 0 FAIL out of 66 checks` (~2 s).

## How the Paper's Headline Numbers Are Produced

Every headline number in the manuscript and supplement is verified automatically by:
```bash
PYTHONPATH=. python3 analysis/verify_numbers.py --data-dir data/results
```

1. **Cfg-5 `N=60` Headline PDR (`0.7883 -> 0.9100`) and HN (`0.1769 -> 0.0491`):**
   - Command: `PYTHONPATH=. python3 experiments/run_main_nsweep.py --config configs/cfg5_v2_g5_bg060.yaml --N 60 --seeds 7000-7049`
   - Read from: `data/results/plot_data_n_sweep.csv` (`environment=='V2_G5_bg060'`, `pool_mode=='unmatched_default'`, `N==60`, columns `pdr_mean`, `hn_mean`).
2. **Unmatched PDR Crossovers — Cfg-5 (`86.71 / 113.22 / 118.72`) and Cfg-2 (`46.39 / 49.22 / 54.83`):**
   - Command: `make main` (50 seeds `7000-7049` across all 15 `N` values of Cfg-5 and Cfg-2).
   - Read from: `data/results/crossover_points.csv` (`pool_mode=='unmatched_default'`, `proposed_method=='PA-SPS (Q=5)'`, `metric=='pdr_pair'`, column `N_star_mean`, with `N_star_ci_lo`, `N_star_ci_hi`).
3. **Matched-Budget Pools (`M=95` for `Q=5`, `M=90` for `Q=10`) & Paired Attribution Contrasts:**
   - Commands:
     - `PYTHONPATH=. python3 experiments/run_matched_budget.py --config configs/cfg5_v2_g5_bg060.yaml --N 10 20 30 40 50 60 70 80 85 90 95 100 110 115 120 --seeds 7000-7049`
     - `PYTHONPATH=. python3 experiments/run_attribution.py --unmatched-raw <raw_u.csv> --matched-raw <raw_mb.csv> --out-csv attribution_paired.csv`
   - Read from: `data/results/plot_data_matched_budget.csv`, `data/results/crossover_points_matched_budget.csv`, and `data/results/attribution_paired.csv` (columns `dPDR_mean`, `dHN_mean`, `dPIR95_mean` and their 95% CIs).
4. **18-Cell Holm-Corrected Anchor-Outage Fallback Grid:**
   - Command: `PYTHONPATH=. python3 experiments/run_fallback_grid.py --env V2_G5_bg060 --N 60 --Q 5 --seeds 7000-7019`
   - Read from: `data/results/fallback_grid_final.csv` (`18` cells, `20` seeds `7000-7019`, Holm-adjusted p-values and `verdict`).
5. **Per-Component Runtime Profile (`N in {24, 60, 100}`):**
   - Command: `PYTHONPATH=. python3 experiments/run_runtime_profile.py`
   - Read from: `data/results/runtime_components.csv` (10 seeds `2000-2009`).

## Reproducing the Paper (Study Map)

| Paper Figure / Table / Supplement | Experiment Script | Config | Seeds (`n`) | Output CSV (`data/results/`) | Approx. Runtime (2 vCPUs) |
|---|---|---|---|---|---:|
| Main Highway Sweeps (Cfg-5 & Cfg-2) | `experiments/run_main_nsweep.py` | `cfg5_v2_g5_bg060.yaml`, `cfg2_v0_g2_bg080.yaml` | `7000-7049` (50) | `plot_data_n_sweep.csv`, `crossover_points.csv`, `regime_map_wtl_q5_q10.csv` | ~2.5 h |
| Matched-Budget Control & Attribution | `experiments/run_matched_budget.py`, `run_attribution.py` | `cfg5_v2_g5_bg060.yaml`, `cfg2_v0_g2_bg080.yaml` | `7000-7049` (50) | `plot_data_matched_budget.csv`, `crossover_points_matched_budget.csv`, `attribution_paired.csv` | ~1.8 h |
| Q-Sweep & Offline `Q*` | `experiments/run_q_sweep.py` | `cfg5_v2_g5_bg060.yaml` | `7000-7049` (50) | `q_sweep_table.csv`, `q_sweep_v2.csv`, `q_star_by_N.csv` | ~25 min |
| Cross-Scenario Panel (A/B/C) | `experiments/run_cross_scenario.py` | `scenarios_abc.yaml` | `7000-7049` (50) | `cross_scenario_density_sweep.csv` | ~45 min |
| Fallback Grid (18 cells, Holm) | `experiments/run_fallback_grid.py` | `fallback_grid.yaml` | `7000-7019` (20) | `fallback_grid_final.csv` | ~20 min |
| Solver Comparison & `K` Sensitivity | `experiments/run_solver_and_k_sens.py` | `base.yaml` | `2000-2019` (20) / `2000-2004` (5) | `fsaals_vs_ga_sa_paired.csv`, `fsaals_ga_sa_budget.csv`, `k_sensitivity_table.csv` | ~20 s |
| Anchor Election & Cold Start | `experiments/run_anchor_election_coldstart.py` | `cfg5_v2_g5_bg060.yaml`, `cfg2_v0_g2_bg080.yaml` | `7000-7019` (20) / `2000-2019` (20) | `anchor_coldstart.csv`, `sb_item6_anchor_election_20s_summary.csv` | ~90 s |
| Mobility & Extrapolation Paired Test | `experiments/run_mobility_extrap.py` | `mobility.yaml` | `7000-7019` (20) | `mobility_extrap_paired.csv` | ~9 min |
| Anchor Reuse, PHY Calibration, Relay, Runtime, Molina 5 km, Parity, Variants | `experiments/run_*.py` | `relay.yaml`, `cfg3_*.yaml`, `tr37885_*.yaml` | See `docs/seed_registry.csv` | Respective CSVs in `data/results/` | < 15 min each |

## Seeds and Statistical Protocol
- **Disjoint seed sets (no test-set tuning):** Development/parity exploration uses seeds `900000-900099`. Final reporting uses fresh seeds `7000-7049` (`n = 50` for main/matched-budget/Q/cross-scenario sweeps) and `7000-7019` (`n = 20` for fallback grid, cold-start, mobility extrapolation). Legacy Stage B / Gate 9 studies use `2000-2049`, `3000-3019`, and `4000-4019` as itemized in `docs/seed_registry.csv`.
- **Confidence intervals & multiplicity:** All means and paired differences report 95% percentile bootstrap CIs (`B = 2,000` resamples over seeds, common random numbers across methods). The 18-cell fallback grid applies step-down Holm-Bonferroni correction (`analysis/stats.py`).

## Data Policy & Zenodo Archive
- **Committed in `data/results/` (~6.3 MB):** All summary tables, plot-ready CSVs, crossover tables, W/T/L regime maps, fallback grid, Q-sweep, runtime profile, and `README_DATA_MAP.md`.
- **Archived externally (`data_archive.zip`, SHA-256 in `data/CHECKSUMS.txt`):** Large raw per-seed CSVs (`nsweep_final_raw.csv`, `matched_budget_baselines_raw.csv`, `anchor_coldstart_raw.csv`, `mobility_extrap_paired_raw.csv`, Gate 9 50-seed raw).
- **Zenodo Archive DOI:** `DOI: to be added after Zenodo deposit`

## Determinism Notes
- Given identical Python/NumPy versions (`Python 3.11.2`, `NumPy 2.1.3`), the same seed reproduces bit-for-bit identical PDR, HN, PIR95, and CBR values (`max |diff| < 1e-12`).
- Minor floating-point rounding differences (`~1e-15`) may appear across different CPU architectures, BLAS backends, or major NumPy upgrades without affecting statistical summaries.

## Known Limitations
- **Packet-level abstraction:** Uses 3GPP TR 37.885 path-loss/shadowing and SINR-to-PDR mapping rather than bit-level LDPC/OFDM waveform simulation.
- **No embedded hardware timing:** Runtime figures in `runtime_components.csv` measure Python/NumPy CPU wall-clock time on Intel Xeon 6985P-C (2 vCPUs), not OBU/DSP firmware latency.
- **Relay queue surrogate:** The Scenario C dedicated-slot relay model (`sim/relay_queue.py`) is a queueing/ranking surrogate rather than a full multi-hop routing stack.
- **Deprecated pool mode:** Legacy `80_slots_1120` is retained in `sim/engine.py` solely for provenance and is marked `DEPRECATED`; see `docs/affected_by_pool_bug.md`.

## How to Cite
See `CITATION.cff` or cite:
```bibtex
@article{fooladi2026tdisac,
  author  = {Fooladi, Vahid and Azmi, Paeiz and Mokari, Nader and Saeedi, Hamid},
  title   = {{TD-ISAC}-Assisted Position-Aware Scheduling for Robust 5G {NR} Mode 2 Sidelink},
  journal = {IEEE Transactions on Vehicular Technology},
  year    = {2026},
  note    = {Under review (VT-2026-04037); Code release v1.0.0, DOI: to be added after Zenodo deposit}
}
```

## Contact & License
- **Corresponding Author:** Vahid Fooladi (`<corresponding-author-email-from-manuscript>`)
- **License:** MIT License (see `LICENSE`).

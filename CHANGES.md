# Packaging Changes (Public Release v1.0.0)

No algorithm, parameter, seed, or archived numerical result was modified during packaging. Only repository layout, documentation, and cleanup changes were applied:

- **Preserved untouched:** `sim/`, `baselines/`, `legacy/`, `config/base.yaml`, `tests/test_*.py`, and all verified summary/plot-ready CSVs in `data/results/`.
- **Excluded internal scratch/intermediate artifacts:** `stage0/`, `stage1/` exploratory runners, intermediate `logs_gate6.zip` / `logs_gate7.zip`, `figures_gate6.zip` / `figures_gate7.zip`, `code_gate7.zip`, `test_output_gate*.txt`, internal working notes (`OPEN_QUESTIONS.md`, `GATE7C_CLOSEOUT_TABLES.md`, `G5_0_RECONCILIATION.md`, `HONESTY_NOTE.md`, `CALIBRATION_LOG.md`), manuscript `.tex` files, and `__pycache__/` directories.
- **Large raw per-seed CSVs excluded from Git:** `nsweep_final_raw.csv`, `matched_budget_baselines_raw.csv`, `anchor_coldstart_raw.csv`, `mobility_extrap_paired_raw.csv`, and `e1_50s_G2_Headline_bg080_scaled_unmatched_default.csv` are archived in `data_archive.zip` with SHA-256 checksums in `data/CHECKSUMS.txt` for Zenodo deposit.
- **Deprecated mode flagged:** Added a `DEPRECATED` comment above `pool_mode == "80_slots_1120"` in `sim/engine.py` (without changing its code path) and guarded `experiments/_common.py` so no new experiment script can invoke it.
- **Module docstrings:** Added one-line paper-section/equation mapping comments at the top of `sim/*.py` and `baselines/*.py` without refactoring functions or signatures.
- Replaced internal `tests/test_gate8_integrity.py` (which imported internal `stage1.*` scaffolding) with self-contained `tests/test_release_integrity.py` covering the public repository layout and CSV integrity.

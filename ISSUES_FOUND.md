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

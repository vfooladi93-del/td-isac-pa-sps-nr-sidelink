# Crossover Estimator (`N*`) Methodology & CI Audit

## 1. Estimator Definition (`first_crossover` in `stage1/rev_p1_package_matched_budget.py`)
1. **Oriented Paired Difference:** For each evaluated vehicle count `N_i` on the discrete grid (ordered `N_1 < N_2 < ... < N_L`) and each seed `s in {7000..7049}` (`n = 50` fresh seeds), form the paired per-seed advantage of `PA-SPS` over baseline `B`:
   - `d(N_i, s) = PDR_PA(N_i, s) - PDR_B(N_i, s)` for PDR (higher is better),
   - `d(N_i, s) = -(HN_PA(N_i, s) - HN_B(N_i, s))` for HN (lower is better),
   - `d(N_i, s) = -(PIR95_PA(N_i, s) - PIR95_B(N_i, s))` for PIR95 (lower is better).
2. **Sign-Change Rule & Linear Interpolation:** Let `d_bar(N_i) = (1/n) sum_s d(N_i, s)` be the sample mean curve. Scan consecutive grid points `(N_i, N_{i+1})` in ascending order of `N`:
   - The **first sign change** is the smallest index `i` where `d_bar(N_i) * d_bar(N_{i+1}) < 0` (or `d_bar(N_i) == 0`).
   - The point estimate `N*` is the linear zero-crossing between those two adjacent grid points:
     `N* = N_i + (0 - d_bar(N_i)) * (N_{i+1} - N_i) / (d_bar(N_{i+1}) - d_bar(N_i))`.
   - Grid resolution is `10` vehicles across `[10, 120]` with `±5`-vehicle refinement around every primary sign change (`V0`: `35, 45, 55`; `V2_G5_bg060`: `85, 95, 115`), bounding linear interpolation error inside a 5-vehicle bracket.
   - If `d_bar(N_i)` has the same sign at all grid points, `N* = NaN` and `regime_status` records `"PA-SPS higher/lower all N in [10,120]"`.

## 2. Bootstrap Confidence Interval Procedure
- **Resampling Unit:** **Seeds** (`n = 50` independent simulation seeds `7000–7049`, resampled jointly across all `N` values using common random numbers to preserve cross-`N` correlation).
- **Bootstrap Count:** `B = 2,000` percentile bootstrap replicates (`ci_level = 0.95`, 2.5th and 97.5th percentiles of `N*_b` over replicates that exhibit a sign change within `[N_min, N_max]`).
- **`boot_cross_frac`:** Fraction of the 2,000 bootstrap replicates that cross zero within `[N_min, N_max]`.

## 3. Programmatic CI Completeness Audit
- **`crossover_points.csv`:** `180` total rows, **`66` reported `N*` values, `0` missing 95% CIs (100% covered)**.
- **`crossover_points_matched_budget.csv`:** `48` total rows, **`25` reported `N*` values, `0` missing 95% CIs (100% covered)**.

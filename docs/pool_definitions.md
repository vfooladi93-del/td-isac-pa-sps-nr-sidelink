# Pool Definitions & P1 Equal-Pool Bug Report (`VT-2026-04037`)

## 1. STOP-AND-REPORT BUG FINDING (`80_slots_1120`)
**Bug confirmed in `sim/engine.py:200–206` + `stage1/gate8_common.py:130`:**
1. **`PA-SPS (Q=5)` in `80_slots_1120` is bit-for-bit identical to `PA-SPS (Q=5)` in `unmatched_default`** (the small mean difference seen previously, `0.9100` vs `0.9106`, was solely `50` seeds vs `20` seeds!).
2. **Root cause in code (`sim/engine.py:200–206`):**
   - `sl = _resolve_tdisac_slots(cfg, method, pattern_tdisac, self.Ns)` resolves `len(sl) = cfg["superframe"]["Q_tdisac"]`.
   - Under `eq_mode == "80_slots_1120"`, `self.x = pattern_from_tdisac(sl, self.Ns)` sets `M_comm = 100 - len(sl)` using each method's own `Q_tdisac` instead of a fixed 80-slot mask (`Q = 20`)!
   - Consequently, in `80_slots_1120`:
     - Baselines (`NR-Std`, `CooSPS`, `Geo-SPS`, configured with `Q_tdisac = 10`) received **`M = 90` communication slots** (`SPS_pool = 441, DS_pool = 9` in `V2`), **NOT `80` slots**.
     - `PA-SPS (Q=10)` received **`M = 90` communication slots** (`SPS_pool = 441, DS_pool = 9`) — matched to baselines at `90` slots, **NOT `80`**.
     - **`PA-SPS (Q=5)` and `PA-SPS-nSRR (Q=5)`** received **`M = 95` communication slots** (`SPS_pool = 465, DS_pool = 10`) — **5 slots LARGER than baselines** and **identical to `unmatched_default`**!
3. **N grid behind previous equal-pool crossovers:** The earlier `80_slots_1120` crossovers (`V0`: `42.34 / 49.88 / 56.12`; `V2`: wins all `N in [20, 100]`) were interpolated from **only 3 points: `N in (20, 60, 100)`** (20 seeds).
4. **Action taken (per STOP rule):** P1 was **stopped before modifying `sim/engine.py` or rerunning `80_slots_1120`**, awaiting user confirmation on whether `80_slots_1120` should be fixed to true `M = 80` for all methods (`Q = 20` slot mask) or matched to `M = 95` (`Q=5`) / `M = 90` (`Q=10`).

## 2. Seed-Level Paired Check (`PA-SPS Q=5`, `unmatched_default` vs `80_slots_1120`)
- **`V0` `N=60`, `PA-SPS (Q=5)` (`n=20` common seeds `7000..7019`):** `max |dPDR| = 0.00000000`, `max |dHN| = 0.00000000` (**20/20 seeds bit-for-bit identical!**).
  - Seed `7000`: `unmatched_default` PDR=`0.619095`, HN=`0.180656` | `80_slots_1120` PDR=`0.619095`, HN=`0.180656`
  - Seed `7001`: `unmatched_default` PDR=`0.646628`, HN=`0.171720` | `80_slots_1120` PDR=`0.646628`, HN=`0.171720`
  - Seed `7002`: `unmatched_default` PDR=`0.664899`, HN=`0.169740` | `80_slots_1120` PDR=`0.664899`, HN=`0.169740`
- **`V2_G5_bg060` `N=60`, `PA-SPS (Q=5)` (`n=20` common seeds `7000..7019`):** `max |dPDR| = 0.00000000`, `max |dHN| = 0.00000000` (**20/20 seeds bit-for-bit identical!**).
  - Seed `7000`: `unmatched_default` PDR=`0.914469`, HN=`0.046004` | `80_slots_1120` PDR=`0.914469`, HN=`0.046004`
  - Seed `7001`: `unmatched_default` PDR=`0.902674`, HN=`0.050435` | `80_slots_1120` PDR=`0.902674`, HN=`0.050435`
  - Seed `7002`: `unmatched_default` PDR=`0.911439`, HN=`0.048282` | `80_slots_1120` PDR=`0.911439`, HN=`0.048282`

## 3. Exact Slot, TD-ISAC, Group, and Pool Table (`V2_G5_bg060`, `G=5`, `N=60`, `N_s=100`)

| `pool_mode` (`cfg["mac"]["equal_pool_mode"]`) | Method | `cfg Q_tdisac` | Comm Slots `M` | TD-ISAC Slots `Q` | Groups/Slot `G` | Total Units `R` | `SPS_pool` | `DS_pool` | Code Path (`sim/engine.py`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `unmatched_default` (`None`) | `NR-Std`, `CooSPS`, `Geo-SPS` | 10 | 100 | 0 | 5 (V0: 2) | 500 (200) | 500 (200) | 500 (200) | L214–218 (`is_pa=False -> x=ones`, `use_part=False`) |
| `unmatched_default` (`None`) | `PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)` | 5 | 95 | 5 | 5 (V0: 2) | 500 (200) | 465 (186) | 10 (4) | L214–218 (`is_pa=True -> x=pattern(sl)`, `_partition_comm_resources`) |
| `unmatched_default` (`None`) | `PA-SPS (Q=10)` | 10 | 90 | 10 | 5 (V0: 2) | 500 (200) | 441 (176) | 9 (4) | L214–218 (`is_pa=True -> x=pattern(sl)`, `_partition_comm_resources`) |
| `80_slots_1120` (BUGGY!) | `NR-Std`, `CooSPS`, `Geo-SPS` | 10 | **90** (not 80!) | 0 | 5 (V0: 2) | 500 (200) | 441 (176) | 9 (4) | L204–206 (`x=pattern(sl)` uses `Q_tdisac=10`), L232 |
| `80_slots_1120` (BUGGY!) | `PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)` | 5 | **95** (not 80!) | 5 | 5 (V0: 2) | 500 (200) | 465 (186) | 10 (4) | L204–206 (`x=pattern(sl)` uses `Q_tdisac=5` — identical to unmatched!), L232 |
| `80_slots_1120` (BUGGY!) | `PA-SPS (Q=10)` | 10 | **90** (not 80!) | 10 | 5 (V0: 2) | 500 (200) | 441 (176) | 9 (4) | L204–206 (`x=pattern(sl)` uses `Q_tdisac=10`), L232 |
| `100_slots_1400_notax_idealised` | `NR-Std`, `CooSPS`, `Geo-SPS` | 10 | 100 | 0 | 5 (V0: 2) | 500 (200) | 490 (196) | 10 (4) | L207–209 (`x=ones`), L243 (`_partition_comm_resources`) |
| `100_slots_1400_notax_idealised` | `PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)` | 5 | 100 | 5 (overlaid) | 5 (V0: 2) | 500 (200) | 490 (196) | 10 (4) | L207–209 (`x=ones`, `tdisac_slots=sl`), L243 |
| `100_slots_1400_notax_idealised` | `PA-SPS (Q=10)` | 10 | 100 | 10 (overlaid) | 5 (V0: 2) | 500 (200) | 490 (196) | 10 (4) | L207–209 (`x=ones`, `tdisac_slots=sl`), L243 |

## Resolution: Explicit Matched-Budget Pools (`matched_budget_Q5` & `matched_budget_Q10`)

Per the P1 decision, `80_slots_1120` is **deprecated** (retained unmodified in legacy CSVs for provenance; **INVALID** for `PA-SPS (Q=5)` / `PA-SPS-nSRR (Q=5)` / `Fixed-Split (Q=20)`, **VALID for `M=90, Q=10` only**) and replaced by two explicit matched-budget modes in `sim/engine.py` without altering `unmatched_default` or `100_slots_1400_notax_idealised`:

| `pool_mode` | Method(s) | Comm Slots `M` | TD-ISAC Slots `Q` | Total Comm Resources `M*G` (`G=2` / `G=5`) | SPS Pool (`G=2` / `G=5`) | DS Pool (`G=2` / `G=5`) | Per-Seed Identity Verified |
|---|---|---:|---:|---:|---:|---:|---|
| `matched_budget_Q5` | `PA-SPS (Q=5)`, `PA-SPS-nSRR (Q=5)` | 95 | 5 | 190 / 475 | 186 / 465 | 4 / 10 | Bit-for-bit identical (`diff < 1e-12`) to `unmatched_default` (`Q=5`) |
| `matched_budget_Q5` | `NR-Std`, `CooSPS (20%-floor)`, `CooSPS (no-floor)`, `Geo-SPS` | 95 | 5 (masked) | 190 / 475 | 186 / 465 | 4 / 10 | Fresh 50-seed (`7000-7049`) runs across all 15 `N` values of `V0` and `V2_G5_bg060` |
| `matched_budget_Q10` | `PA-SPS (Q=10)` | 90 | 10 | 180 / 450 | 176 / 441 | 4 / 9 | Bit-for-bit identical (`diff < 1e-12`) to `unmatched_default` (`Q=10`) & legacy `80_slots_1120` (`Q=10`) |
| `matched_budget_Q10` | `NR-Std`, `CooSPS (20%-floor)`, `CooSPS (no-floor)`, `Geo-SPS` | 90 | 10 (masked) | 180 / 450 | 176 / 441 | 4 / 9 | Bit-for-bit identical (`diff < 1e-12`) to legacy `80_slots_1120` baselines (`N={20,60,100}`, `7000-7019`); extended to all 15 `N` values × 50 seeds (`7000-7049`) with full non-NaN CBR |

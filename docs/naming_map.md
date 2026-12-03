# Internal-to-Paper Naming Map

Internal identifiers are preserved in code and archived CSVs to guarantee bit-for-bit compatibility with `analysis/verify_numbers.py` and existing data tables.

| Internal Code / CSV Identifier | Paper Name | Notes |
|---|---|---|
| `V2_G5_bg060` | **Cfg-5** | Primary 20 MHz 5-group highway configuration (`G = 5`, 2 subch/CAM, `bg = 0.60` scaled, `alpha = 3.0`) |
| `V0` / `G2_Headline_bg080_scaled` | **Cfg-2** | Saturation-regime 2-group highway configuration (`G = 2`, 5 subch/CAM, `bg = 0.80` scaled, `alpha = 3.0`) |
| `V2_G3_bg060` | **Cfg-3** | Intermediate 3-group configuration (`G = 3`, 3 subch/CAM, `bg = 0.60` scaled) |
| `V1_bg040` / `V1_bg060` | **Cfg-2 (`bg = 0.40` / `0.60`)** | Background-load sensitivity variants of Cfg-2 |
| `V2_G5_bg060_alpha22` | **Cfg-5 (`alpha = 2.2`)** | Path-loss exponent sensitivity variant of Cfg-5 |
| `V3_70kmh_TR37885` / `V3_140kmh_TR37885` | **TR 37.885 70 / 140 km/h** | Highway speed variants |
| `PA-SPS` / `PA-SPS (Q=5)` / `PA-SPS (Q=10)` | **PA-SPS (`Q=5` / `Q=10`)** | Proposed TD-ISAC-assisted position-aware SPS |
| `PA-SPS-nSRR` / `PA-SPS-nSRR (Q=5)` | **PA-SPS without SRR** | Ablation with SRR penalty disabled (`w_srr = 0`) |
| `NR-Std` | **NR-Std** | 5G NR Mode 2 sensing-based SPS baseline (only NR baseline) |
| `CooSPS-20pct` / `CooSPS (20%-floor)` | **CooSPS (20%-floor)** | Cooperative 2-hop Mode 2(a) with 20% minimum candidate floor |
| `CooSPS` / `CooSPS (no-floor)` | **CooSPS (no-floor)** | Cooperative 2-hop Mode 2(a) without candidate floor |
| `Geo-SPS` | **Geo-SPS** | Position-indexed Mode 2 adaptation (Molina-Masegosa et al., TVT 2019) |
| `unmatched_default` | **Unmatched pool** | Baselines `M = 100` slots; `PA-SPS` `M = 100 - Q` slots |
| `matched_budget_Q5` | **Matched-budget (`Q=5`, `M=95`)** | Baselines and `PA-SPS (Q=5)` share the identical 5-slot TD-ISAC mask (`M = 95`) |
| `matched_budget_Q10` | **Matched-budget (`Q=10`, `M=90`)** | Baselines and `PA-SPS (Q=10)` share the identical 10-slot TD-ISAC mask (`M = 90`) |
| `100_slots_1400_notax_idealised` | **Idealized no-tax (`M=100`)** | Idealized zero-slot-cost upper bound (`M = 100` for all methods) |
| `80_slots_1120` | **DEPRECATED** | Legacy mis-specified mode (baselines `M=90`, `PA-SPS Q=5` `M=95`); do not use for `Q=5` |

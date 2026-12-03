"""Verify every headline paper number, table value, matched-budget contrast, fallback count,
runtime profile, K sensitivity, cold start, and mobility paired test against data/results/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify paper numbers against archived result CSVs.")
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "results")
    args = ap.parse_args()
    root = args.data_dir

    claims = pd.read_csv(root / "text_claims.csv")
    n_pass = 0
    n_fail = 0

    def record(ok: bool, label: str, detail: str = "") -> None:
        nonlocal n_pass, n_fail
        status = "PASS" if ok else "FAIL"
        print(f"{status:5s} {label}" + (f" | {detail}" if detail else ""))
        if ok:
            n_pass += 1
        else:
            n_fail += 1

    # 1. All text_claims.csv rows (45 claims: Gate 9, Stage B, Revision, Final Gaps)
    for _, row in claims.iterrows():
        df = pd.read_csv(root / row["source_csv"])
        filt_expr, col = [p.strip() for p in str(row["source_filter"]).split("|", 1)]
        sub = df.query(filt_expr)
        if sub.empty:
            record(False, f"{row['claim_id']} ({row['source_csv']}:{col})", f"empty filter: {filt_expr}")
            continue
        recomp = float(sub[col].mean())
        val = float(row["value"])
        dec = int(row["decimals"])
        ok = round(recomp, dec) == round(val, dec)
        record(ok, f"{row['claim_id']} ({row['source_csv']}:{col})",
               f"paper={val:.{dec}f} recomputed={round(recomp, dec):.{dec}f} (raw={recomp:.6f})")

    # 2. Abstract & Table IV headline checks (Cfg-5 N=60, crossovers in Cfg-5 & Cfg-2)
    nsweep = pd.read_csv(root / "plot_data_n_sweep.csv")
    cross = pd.read_csv(root / "crossover_points.csv")

    def get_val(df, q, col):
        return float(df.query(q)[col].mean())

    pdr_nr_c5 = get_val(nsweep, "environment=='V2_G5_bg060' and pool_mode=='unmatched_default' and N==60 and method=='NR-Std'", "pdr_mean")
    pdr_pa_c5 = get_val(nsweep, "environment=='V2_G5_bg060' and pool_mode=='unmatched_default' and N==60 and method=='PA-SPS (Q=5)'", "pdr_mean")
    hn_nr_c5 = get_val(nsweep, "environment=='V2_G5_bg060' and pool_mode=='unmatched_default' and N==60 and method=='NR-Std'", "hn_mean")
    hn_pa_c5 = get_val(nsweep, "environment=='V2_G5_bg060' and pool_mode=='unmatched_default' and N==60 and method=='PA-SPS (Q=5)'", "hn_mean")
    record(round(pdr_nr_c5, 4) == 0.7883 and round(pdr_pa_c5, 4) == 0.9100,
           "ABS-01: Cfg-5 N=60 PDR NR-Std -> PA-SPS(Q=5) (plot_data_n_sweep.csv:pdr_mean)",
           f"{pdr_nr_c5:.4f} -> {pdr_pa_c5:.4f}")
    record(round(hn_nr_c5, 4) == 0.1769 and round(hn_pa_c5, 4) == 0.0491,
           "ABS-02: Cfg-5 N=60 HN NR-Std -> PA-SPS(Q=5) (plot_data_n_sweep.csv:hn_mean)",
           f"{hn_nr_c5:.4f} -> {hn_pa_c5:.4f}")

    # Table IV crossovers in Cfg-5 (86.71 / 113.22 / 118.72) and Cfg-2 (46.39 / 49.22 / 54.83)
    for cid, env, bl, expected in [
        ("T4-01", "V2_G5_bg060", "CooSPS (20%-floor)", 86.71),
        ("T4-02", "V2_G5_bg060", "Geo-SPS", 113.22),
        ("T4-03", "V2_G5_bg060", "NR-Std", 118.72),
        ("T4-04", "V0", "CooSPS (20%-floor)", 46.39),
        ("T4-05", "V0", "Geo-SPS", 49.22),
        ("T4-06", "V0", "NR-Std", 54.83),
    ]:
        v = get_val(cross, f"environment=='{env}' and pool_mode=='unmatched_default' and proposed_method=='PA-SPS (Q=5)' and baseline_method=='{bl}' and metric=='pdr_pair'", "N_star_mean")
        record(round(v, 2) == expected, f"{cid}: {env} PDR N* vs {bl} (crossover_points.csv:N_star_mean)", f"paper={expected:.2f} raw={v:.4f}")

    # 3. Table III frozen parameters check
    sim_p = pd.read_csv(root / "sim_parameters.csv")
    record(len(sim_p) >= 20 and "parameter" in sim_p.columns,
           "T3-01: Table III sim_parameters.csv present & populated (sim_parameters.csv)",
           f"rows={len(sim_p)}")

    # 4. Matched-budget pools & attribution contrasts (C1)
    mb_plot = pd.read_csv(root / "plot_data_matched_budget.csv")
    mb_cross = pd.read_csv(root / "crossover_points_matched_budget.csv")
    mb_wtl = pd.read_csv(root / "regime_map_wtl_matched_budget.csv")
    mb_aud = pd.read_csv(root / "matched_budget_old80_audit.csv")
    attr = pd.read_csv(root / "attribution_paired.csv")

    record(len(mb_plot) == 330 and (mb_plot["n_seeds"] == 50).all() and int(mb_plot.isna().sum().sum()) == 0,
           "MB-01: plot_data_matched_budget.csv 330 rows, 50 seeds, 0 NaNs")
    unm_q5 = nsweep[(nsweep["pool_mode"] == "unmatched_default") & (nsweep["method"] == "PA-SPS (Q=5)")].sort_values(["environment", "N"])
    mb_q5 = mb_plot[(mb_plot["pool_mode"] == "matched_budget_Q5") & (mb_plot["method"] == "PA-SPS (Q=5)")].sort_values(["environment", "N"])
    record(len(unm_q5) == len(mb_q5) == 30 and float(abs(unm_q5["pdr_mean"].to_numpy() - mb_q5["pdr_mean"].to_numpy()).max()) < 1e-12,
           "MB-02: PA-SPS (Q=5) matched_budget_Q5 == unmatched_default (<1e-12)")
    record(len(mb_cross) == 48 and len(mb_wtl) == 720 and (mb_cross["n_seeds"] == 50).all(),
           "MB-03: crossover_points_matched_budget.csv (48) & regime_map_wtl_matched_budget.csv (720)")
    record(int((mb_aud["verdict"] == "VALID_RELABEL_MATCHED_BUDGET_Q10").sum()) == 30
           and int((mb_aud["verdict"] == "INVALID_FOR_EQUAL_POOL_COMPARISON").sum()) == 12
           and int((mb_aud["verdict"] == "MISMATCH").sum()) == 0,
           "MB-04: matched_budget_old80_audit.csv 30 VALID Q10, 12 INVALID Q5, 0 MISMATCH")
    sel_c5_60 = get_val(attr, "environment=='V2_G5_bg060' and N==60 and contrast=='selection_policy_equal_budget'", "dPDR_mean")
    srr_c5_60 = get_val(attr, "environment=='V2_G5_bg060' and N==60 and contrast=='srr_increment_equal_budget'", "dPDR_mean")
    cost_c5_60 = get_val(attr, "environment=='V2_G5_bg060' and N==60 and contrast=='slot_budget_cost_Q5'", "dPDR_mean")
    record(len(attr) == 120 and round(sel_c5_60, 4) == 0.1232 and round(srr_c5_60, 4) == 0.0024 and round(cost_c5_60, 4) == -0.0039,
           "C1-01: attribution_paired.csv Cfg-5 N=60 decomposition (dPDR_mean)",
           f"sel={sel_c5_60:+.4f}, srr={srr_c5_60:+.4f}, slot_cost={cost_c5_60:+.4f}")

    # 5. 18-cell Holm fallback grid
    fb = pd.read_csv(root / "fallback_grid_final.csv")
    record(len(fb) == 18 and (fb["n_seeds"] == 20).all(),
           "FB-01: fallback_grid_final.csv 18 cells, 20 seeds (7000-7019)",
           f"verdicts={fb['verdict'].value_counts().to_dict() if 'verdict' in fb.columns else 'n/a'}")

    # 6. Runtime profile
    rt = pd.read_csv(root / "runtime_components.csv")
    record(len(rt) >= 3, "RT-01: runtime_components.csv populated", f"rows={len(rt)}")

    # 7. Q-sweep, K sensitivity, cold start, mobility extrapolation, seed registry
    qs = pd.read_csv(root / "q_sweep_table.csv")
    record(len(qs) == 12 and int(qs["C2_feasible"].sum()) == 8,
           "C2-01: q_sweep_table.csv 12 rows, 8 C2_feasible (Q>=5)")
    ks = pd.read_csv(root / "k_sensitivity_table.csv")
    record(list(ks["K"]) == [250, 500, 1000] and (ks["Q_selected_mode"] == 5).all(),
           "C6-01: k_sensitivity_table.csv K={250,500,1000}, Q_opt=5 all")
    cs = pd.read_csv(root / "anchor_coldstart.csv")
    record(len(cs) == 4 and (cs["n_seeds"] == 20).all(),
           "C7-01: anchor_coldstart.csv 4 regimes, 20 seeds (7000-7019)",
           f"ttc_mean={cs['ttc_sf_mean'].round(2).tolist()}")
    mob = pd.read_csv(root / "mobility_extrap_paired.csv")
    record(len(mob) == 8 and (mob["n_seeds"] == 20).all(),
           "C8-01: mobility_extrap_paired.csv 8 cells (2 envs x 4 speeds), 20 seeds")
    sr = pd.read_csv(root / "seed_registry.csv")
    record(not sr["n_seeds"].astype(str).str.contains("10-20").any(),
           "C9-01: seed_registry.csv has 0 mixed-n rows", f"studies={len(sr)}")

    # 8. Forbidden NR baseline label check across all CSVs
    bad = [p.name for p in sorted(root.glob("*.csv")) if ("NR-Std (b)" in p.read_text(errors="ignore") or "3GPP-20%" in p.read_text(errors="ignore"))]
    record(len(bad) == 0, "NR-01: Zero NR-Std (b) / 3GPP-20% rows across all CSVs", f"hits={bad}")

    print(f"\nTOTAL: {n_pass} PASS, {n_fail} FAIL out of {n_pass + n_fail} checks.")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

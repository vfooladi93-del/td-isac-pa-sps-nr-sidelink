"""Export plot-ready summary CSVs, crossover tables, and W/T/L regime maps from raw per-seed CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.stats import bootstrap_ci, first_crossover, wtl_verdict


def summarize_sweep(raw_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    nr_cbr = (
        raw_df[raw_df["method"] == "NR-Std"]
        .groupby(["environment", "pool_mode", "N"])["cbr_mean"]
        .mean()
        .to_dict()
    )
    rows = []
    for (env, g_val, pm, n_val, vkl, meth, q_val), grp in raw_df.groupby(
        ["environment", "G", "pool_mode", "N", "veh_per_km_lane", "method", "Q"], sort=True
    ):
        seeds = sorted(grp["seed"].unique())
        p_m, p_lo, p_hi = bootstrap_ci(grp["pdr_pair"].to_numpy(), seed=101)
        h_m, h_lo, h_hi = bootstrap_ci(grp["hn_pair"].to_numpy(), seed=102)
        r_m, r_lo, r_hi = bootstrap_ci(grp["pir95_ms"].to_numpy(), seed=103)
        c_m, c_lo, c_hi = bootstrap_ci(grp["cbr_mean"].to_numpy(), seed=104)
        rows.append({
            "environment": env, "G": int(g_val), "pool_mode": pm, "N": int(n_val),
            "veh_per_km_lane": float(vkl), "method": meth, "Q": int(q_val),
            "n_seeds": len(seeds), "seed_range": f"{min(seeds)}-{max(seeds)}",
            "ci_level": 0.95, "ci_method": "bootstrap_2000",
            "pdr_mean": p_m, "pdr_ci_lo": p_lo, "pdr_ci_hi": p_hi,
            "hn_mean": h_m, "hn_ci_lo": h_lo, "hn_ci_hi": h_hi,
            "pir95_mean": r_m, "pir95_ci_lo": r_lo, "pir95_ci_hi": r_hi,
            "cbr_mean": c_m, "cbr_ci_lo": c_lo, "cbr_ci_hi": c_hi,
            "nr_std_cbr_mean": float(nr_cbr.get((env, pm, n_val), float("nan"))),
        })
    df_out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    return df_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize a raw per-seed sweep CSV into plot-ready CSV.")
    ap.add_argument("--raw-csv", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args()
    df = summarize_sweep(pd.read_csv(args.raw_csv), args.out_csv)
    print(f"Exported {args.out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()

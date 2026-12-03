"""C1: Compute paired attribution contrasts (selection policy, SRR increment, slot-budget cost) from raw sweeps."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.stats import bootstrap_ci


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute matched-budget attribution contrasts.")
    ap.add_argument("--unmatched-raw", type=Path, required=True)
    ap.add_argument("--matched-raw", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    args = ap.parse_args()
    df_u = pd.read_csv(args.unmatched_raw)
    df_m = pd.read_csv(args.matched_raw)
    rows = []
    for env in sorted(df_m["environment"].unique()):
        sub_u = df_u[(df_u.environment == env) & (df_u.pool_mode == "unmatched_default")]
        sub_m = df_m[(df_m.environment == env) & (df_m.pool_mode == "matched_budget_Q5")]
        for n_val in sorted(sub_m["N"].unique()):
            nr100 = sub_u[(sub_u.N == n_val) & (sub_u.method == "NR-Std")].sort_values("seed")
            nr95 = sub_m[(sub_m.N == n_val) & (sub_m.method == "NR-Std")].sort_values("seed")
            nsrr95 = sub_u[(sub_u.N == n_val) & (sub_u.method == "PA-SPS-nSRR (Q=5)")].sort_values("seed")
            pa95 = sub_u[(sub_u.N == n_val) & (sub_u.method == "PA-SPS (Q=5)")].sort_values("seed")
            for cname, ma, mb, da, db in [
                ("selection_policy_equal_budget", "PA-SPS-nSRR (Q=5, M=95)", "NR-Std (M=95)", nsrr95, nr95),
                ("srr_increment_equal_budget", "PA-SPS (Q=5, M=95)", "PA-SPS-nSRR (Q=5, M=95)", pa95, nsrr95),
                ("slot_budget_cost_Q5", "NR-Std (M=95)", "NR-Std (M=100)", nr95, nr100),
            ]:
                rec = {"environment": env, "N": int(n_val), "contrast": cname, "method_a": ma, "method_b": mb, "n_seeds": len(da)}
                for met, pfx in [("pdr_pair", "dPDR"), ("hn_pair", "dHN"), ("pir95_ms", "dPIR95")]:
                    m, lo, hi = bootstrap_ci(da[met].to_numpy() - db[met].to_numpy(), seed=300 + int(n_val))
                    rec[f"{pfx}_mean"], rec[f"{pfx}_ci_lo"], rec[f"{pfx}_ci_hi"] = m, lo, hi
                rows.append(rec)
    out = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} ({len(out)} rows)")


if __name__ == "__main__":
    main()

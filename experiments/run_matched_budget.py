"""C1: Run explicit matched-budget pool sweeps (matched_budget_Q5 M=95 and matched_budget_Q10 M=90)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

from sim.common import load_config
from experiments._common import (
    BASELINE_METHODS, N_SF_DEFAULT, WARMUP_DEFAULT,
    build_trace, load_env_profile, make_overrides, parse_seeds, run_one,
)


def _task(args):
    env_name, g_val, N, seed = args
    cfg0 = load_config(overrides=make_overrides(env_name, 10, "matched_budget_Q10"))
    tr = build_trace(cfg0, "B", N, seed, N_SF_DEFAULT)
    rows = []
    for pm, q_val in [("matched_budget_Q5", 5), ("matched_budget_Q10", 10)]:
        for m_lbl, m_code in BASELINE_METHODS:
            cfg = load_config(overrides=make_overrides(env_name, q_val, pm))
            r = run_one(cfg, "B", N, seed, m_code, trace=tr)
            rows.append({"environment": env_name, "G": g_val, "pool_mode": pm, "N": N, "veh_per_km_lane": N / 9.0, "method": m_lbl, "Q": q_val, "seed": seed, **r})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run matched-budget Q5 (M=95) and Q10 (M=90) baseline sweeps.")
    ap.add_argument("--config", type=Path, default=Path("configs/cfg5_v2_g5_bg060.yaml"))
    ap.add_argument("--N", type=int, nargs="+", default=[20, 60, 100])
    ap.add_argument("--seeds", default="7000-7004")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()
    env_name, prof = load_env_profile(args.config)
    tasks = [(env_name, int(prof["G"]), n, s) for n in args.N for s in parse_seeds(args.seeds)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_task, tasks):
            rows.extend(res)
    df = pd.DataFrame(rows)
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
    print(df.groupby(["pool_mode", "N", "method"])[["pdr_pair", "hn_pair", "cbr_mean"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

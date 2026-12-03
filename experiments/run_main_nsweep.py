"""Run unmatched-pool N sweeps for Cfg-5 (V2_G5_bg060) or Cfg-2 (V0)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

from sim.common import load_config
from experiments._common import (
    METHODS_MAIN, N_SF_DEFAULT, WARMUP_DEFAULT,
    build_trace, load_env_profile, make_overrides, parse_seeds, run_one,
)


def _task(args):
    env_name, g_val, pool_mode, N, seed, n_sf, warmup = args
    cfg0 = load_config(overrides=make_overrides(env_name, 10, pool_mode))
    tr = build_trace(cfg0, "B", N, seed, n_sf)
    out = []
    for m_lbl, m_code, q_val in METHODS_MAIN:
        cfg = load_config(overrides=make_overrides(env_name, q_val, pool_mode))
        r = run_one(cfg, "B", N, seed, m_code, trace=tr, n_sf=n_sf, warmup=warmup)
        out.append({
            "environment": env_name, "G": g_val, "pool_mode": pool_mode,
            "N": N, "veh_per_km_lane": N / 9.0, "method": m_lbl, "Q": q_val, "seed": seed,
            **r,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run main unmatched-pool N sweep.")
    ap.add_argument("--config", type=Path, default=Path("configs/cfg5_v2_g5_bg060.yaml"))
    ap.add_argument("--pool-mode", default="unmatched_default", choices=["unmatched_default", "100_slots_1400_notax"])
    ap.add_argument("--N", type=int, nargs="+", default=[60])
    ap.add_argument("--seeds", default="7000-7004")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="Short 60-sf smoke check.")
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    env_name, prof = load_env_profile(args.config)
    seeds = parse_seeds(args.seeds)
    n_sf, warmup = (60, 20) if args.smoke else (N_SF_DEFAULT, WARMUP_DEFAULT)
    tasks = [(env_name, int(prof["G"]), args.pool_mode, n, s, n_sf, warmup) for n in args.N for s in seeds]

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_task, tasks):
            rows.extend(res)
    df = pd.DataFrame(rows)
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"Saved {args.out_csv} ({len(df)} rows)")
    print(df.groupby(["environment", "N", "method"])[["pdr_pair", "hn_pair", "pir95_ms", "cbr_mean"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

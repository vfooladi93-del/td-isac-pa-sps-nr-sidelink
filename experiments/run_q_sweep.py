"""C2: Q-sweep study (Q in {2,3,5,7,10,15} at N=60,90 in Cfg-5) with C2 feasibility and FSAA-LS surrogate J."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from sim.common import load_config
from sim.superframe import uniform_pattern, cyclic_max_gap_slots
from experiments._common import build_trace, load_env_profile, make_overrides, parse_seeds, run_one


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Q-sweep in Cfg-5.")
    ap.add_argument("--config", type=Path, default=Path("configs/cfg5_v2_g5_bg060.yaml"))
    ap.add_argument("--N", type=int, nargs="+", default=[60, 90])
    ap.add_argument("--Q", type=int, nargs="+", default=[2, 3, 5, 7, 10, 15])
    ap.add_argument("--seeds", default="7000-7004")
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()
    env_name, prof = load_env_profile(args.config)
    rows = []
    for n in args.N:
        for s in parse_seeds(args.seeds):
            cfg0 = load_config(overrides=make_overrides(env_name, 5))
            tr = build_trace(cfg0, "B", n, s)
            for q in args.Q:
                cfg = load_config(overrides=make_overrides(env_name, q))
                r = run_one(cfg, "B", n, s, "PA-SPS", trace=tr)
                mg = float(cyclic_max_gap_slots(uniform_pattern(q, 100)))
                rows.append({"environment": env_name, "N": n, "Q": q, "C2_feasible": mg <= 20.0, "seed": s, **r})
    df = pd.DataFrame(rows)
    if args.out_csv:
        df.to_csv(args.out_csv, index=False)
    print(df.groupby(["N", "Q", "C2_feasible"])[["pdr_pair", "hn_pair"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

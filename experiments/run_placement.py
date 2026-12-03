"""E5: TD-ISAC slot placement factorial (uniform, FSAA-LS, clustered) at N=60."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from sim.common import load_config
from sim.superframe import uniform_pattern
from sim.engine import Simulation
from experiments._common import build_trace, make_overrides, parse_seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E5 placement comparison (uniform vs clustered).")
    ap.add_argument("--env", default="V0")
    ap.add_argument("--N", type=int, default=60)
    ap.add_argument("--Q", type=int, default=10)
    ap.add_argument("--seeds", default="2000-2004")
    args = ap.parse_args()
    rows = []
    for s in parse_seeds(args.seeds):
        cfg = load_config(overrides=make_overrides(args.env, args.Q))
        tr = build_trace(cfg, "B", args.N, s)
        pats = {"uniform": np.flatnonzero(uniform_pattern(args.Q, 100)), "clustered": np.arange(args.Q)}
        for name, pat in pats.items():
            sim = Simulation(cfg, "B", args.N, s, "PA-SPS", pattern_tdisac=pat, n_sf=300, warmup=100)
            m = sim.run(trace=tr)
            rows.append({"placement": name, "seed": s, "pdr": m.pair_ok / max(1, m.pair_tot), "hn": m.hn_fail / max(1, m.pair_tot)})
    print(pd.DataFrame(rows).groupby("placement")[["pdr", "hn"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

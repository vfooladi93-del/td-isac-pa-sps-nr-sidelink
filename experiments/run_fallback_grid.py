"""W3: Anchor-outage fallback grid (18-cell Holm-corrected study; see docs/fallback_definition.md)."""
from __future__ import annotations

import argparse
import pandas as pd

from sim.common import load_config
from sim.engine import Simulation
from experiments._common import build_trace, make_overrides, parse_seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Run paired fallback vs no-fallback anchor-outage cell.")
    ap.add_argument("--env", default="V2_G5_bg060")
    ap.add_argument("--N", type=int, default=60)
    ap.add_argument("--Q", type=int, default=5)
    ap.add_argument("--outage-len", type=int, default=20)
    ap.add_argument("--seeds", default="7000-7004")
    args = ap.parse_args()
    rows = []
    for s in parse_seeds(args.seeds):
        cfg = load_config(overrides=make_overrides(args.env, args.Q))
        tr = build_trace(cfg, "B", args.N, s)
        for fb in (False, True):
            ov = make_overrides(args.env, args.Q, extra={"anchor": {"fallback_enabled": fb}})
            sim = Simulation(load_config(overrides=ov), "B", args.N, s, "PA-SPS", outage=(150, 150 + args.outage_len), n_sf=300, warmup=100)
            m = sim.run(trace=tr)
            rows.append({"fallback": fb, "seed": s, "pdr": m.pair_ok / max(1, m.pair_tot), "hn": m.hn_fail / max(1, m.pair_tot)})
    print(pd.DataFrame(rows).groupby("fallback")[["pdr", "hn"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

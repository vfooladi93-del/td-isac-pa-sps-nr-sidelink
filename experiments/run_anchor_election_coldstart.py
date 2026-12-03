"""C7 / Item 6: Anchor election agreement and cold-start time-to-consensus (delta_hys in {0, 20} m)."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from sim.common import load_config
from sim.engine import Simulation
from experiments._common import build_trace, make_overrides, parse_seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Run anchor cold-start time-to-consensus.")
    ap.add_argument("--env", default="V2_G5_bg060")
    ap.add_argument("--hys", type=float, nargs="+", default=[0.0, 20.0])
    ap.add_argument("--seeds", default="7000-7004")
    args = ap.parse_args()
    rows = []
    for h in args.hys:
        for s in parse_seeds(args.seeds):
            cfg = load_config(overrides=make_overrides(args.env, 5, extra={"anchor": {"delta_hys_m": h}}))
            tr = build_trace(cfg, "B", 60, s, n_sf=200)
            sim = Simulation(cfg, "B", 60, s, "PA-SPS", n_sf=200, warmup=0)
            ag = np.zeros(200)
            ps = pd_ = pm = 0
            for t in range(200):
                sim.step(t, trace_step=tr[t])
                ds = int(sim.m.anchor_sections_sf) - ps
                dd = int(sim.m.anchor_duplicate_sf) - pd_
                dm = int(sim.m.anchor_missing_sf) - pm
                ps, pd_, pm = int(sim.m.anchor_sections_sf), int(sim.m.anchor_duplicate_sf), int(sim.m.anchor_missing_sf)
                ag[t] = max(0.0, 1.0 - (dd + dm) / ds) if ds > 0 else 1.0
            ss = float(ag[100:200].mean())
            hits = np.flatnonzero(ag >= 0.95 * ss)
            rows.append({"delta_hys_m": h, "seed": s, "ttc_sf": int(hits[0] + 1) if hits.size else 200, "steady_agree": ss})
    print(pd.DataFrame(rows).groupby("delta_hys_m")[["ttc_sf", "steady_agree"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()

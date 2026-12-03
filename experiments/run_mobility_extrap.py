"""C8: Paired pasps.kinematic_extrapolation on vs off at v in {30,70,110,130} km/h, N=60."""
from __future__ import annotations

import argparse
import pandas as pd

from sim.common import load_config
from experiments._common import build_trace, make_overrides, parse_seeds, run_one


def main() -> None:
    ap = argparse.ArgumentParser(description="Run paired kinematic extrapolation on vs off.")
    ap.add_argument("--env", default="V2_G5_bg060")
    ap.add_argument("--speeds", type=float, nargs="+", default=[30.0, 70.0, 110.0, 130.0])
    ap.add_argument("--seeds", default="7000-7004")
    args = ap.parse_args()
    rows = []
    for v in args.speeds:
        for s in parse_seeds(args.seeds):
            cfg_off = load_config(overrides=make_overrides(args.env, 5, extra={"scenarios": {"B": {"v_kmh": [v, v]}}, "pasps": {"kinematic_extrapolation": False}}))
            cfg_on = load_config(overrides=make_overrides(args.env, 5, extra={"scenarios": {"B": {"v_kmh": [v, v]}}, "pasps": {"kinematic_extrapolation": True}}))
            tr = build_trace(cfg_off, "B", 60, s)
            r0 = run_one(cfg_off, "B", 60, s, "PA-SPS", trace=tr)
            r1 = run_one(cfg_on, "B", 60, s, "PA-SPS", trace=tr)
            rows.append({"v_kmh": v, "seed": s, "dPDR": r1["pdr_pair"] - r0["pdr_pair"], "dHN": r1["hn_pair"] - r0["hn_pair"]})
    print(pd.DataFrame(rows).groupby("v_kmh")[["dPDR", "dHN"]].mean().round(5).to_string())


if __name__ == "__main__":
    main()

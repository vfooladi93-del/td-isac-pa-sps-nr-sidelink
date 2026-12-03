"""Baseline parity grid audit (NR-Std p_re/theta_busy; Geo-SPS M_win/mu/eta; 10 dev seeds 900000-900009)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived baseline parity grid (dev seeds 900000-900009).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "baseline_parity_dev.csv").to_string(index=False))


if __name__ == "__main__":
    main()

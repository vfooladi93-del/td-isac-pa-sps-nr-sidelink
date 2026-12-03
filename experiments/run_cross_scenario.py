"""W2: Cross-scenario density-matched sweep (Scenarios A, B, C; 4..14 veh/lane-km; 50 seeds 7000-7049)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived cross-scenario density sweep (50 seeds 7000-7049).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "cross_scenario_density_sweep.csv").head(12).to_string(index=False))


if __name__ == "__main__":
    main()

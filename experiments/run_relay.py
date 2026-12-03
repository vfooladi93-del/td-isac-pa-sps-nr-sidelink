"""Item 1: Dedicated-slot relay queue surrogate validation in Scenario C (20 fresh seeds 4000-4019)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived Scenario C relay validation (20 seeds 4000-4019).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "sb_item1_relay_fresh_4000_20s_raw.csv").groupby("lambda_pkt_per_sf").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()

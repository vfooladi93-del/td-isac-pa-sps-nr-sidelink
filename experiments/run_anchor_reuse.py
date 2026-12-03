"""Item 3: Spatial reuse of anchor TD-ISAC resources across sections (see data/results/sb_item3_anchor_reuse_10s_summary.csv)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived anchor spatial reuse summary (10 seeds 2000-2009).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "sb_item3_anchor_reuse_10s_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()

"""Supplementary scenario variants (Cfg-3, Cfg-2 bg=0.40/0.60, Cfg-5 alpha=2.2, TR 37.885 70/140 km/h)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived scenario variant final summary.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "variants_final.csv").head(20).to_string(index=False))


if __name__ == "__main__":
    main()

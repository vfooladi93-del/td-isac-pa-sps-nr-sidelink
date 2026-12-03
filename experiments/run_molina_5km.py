"""Molina-Masegosa et al. (IEEE TVT 2019) 5 km reference validation."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived Molina 5 km validation report.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "validation_report.csv").to_string(index=False))


if __name__ == "__main__":
    main()

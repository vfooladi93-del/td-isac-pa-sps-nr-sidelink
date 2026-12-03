"""Item 5: Per-component runtime profile at N in {24, 60, 100} (10 seeds 2000-2009)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived runtime profile (10 seeds 2000-2009).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    print(pd.read_csv(args.data_dir / "runtime_components.csv").to_string(index=False))


if __name__ == "__main__":
    main()

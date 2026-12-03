"""Item 2: PHY proxy calibration (AUC) and w_phy=0 ablation (see data/results/sb_item2_wphy0_and_link_auc_20s_raw.csv)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect archived PHY calibration & w_phy=0 ablation (20 seeds 3000-3019).")
    ap.add_argument("--data-dir", type=Path, default=Path("data/results"))
    args = ap.parse_args()
    df = pd.read_csv(args.data_dir / "sb_item2_wphy0_and_link_auc_20s_raw.csv")
    print(df.groupby([c for c in ["N", "variant", "method"] if c in df.columns]).mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()

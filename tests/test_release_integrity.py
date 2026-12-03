"""Release integrity & matched-budget invariants test suite."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from sim.common import load_config
from experiments._common import build_trace, make_overrides, run_one


def test_matched_budget_q5_identity():
    """PA-SPS (Q=5) in matched_budget_Q5 must be bit-for-bit identical to unmatched_default."""
    cfg_u = load_config(overrides=make_overrides("V2_G5_bg060", 5, "unmatched_default"))
    cfg_m = load_config(overrides=make_overrides("V2_G5_bg060", 5, "matched_budget_Q5"))
    tr = build_trace(cfg_u, "B", 20, 7000, n_sf=60)
    r_u = run_one(cfg_u, "B", 20, 7000, "PA-SPS", trace=tr, n_sf=60, warmup=20)
    r_m = run_one(cfg_m, "B", 20, 7000, "PA-SPS", trace=tr, n_sf=60, warmup=20)
    for k in ("pdr_pair", "hn_pair", "pir95_ms", "cbr_mean"):
        assert np.isclose(r_u[k], r_m[k], atol=1e-12), f"Mismatch on {k}: {r_u[k]} vs {r_m[k]}"


def test_deprecated_80_slots_blocked_in_experiments():
    """experiments._common.make_overrides must reject deprecated 80_slots_1120."""
    try:
        make_overrides("V2_G5_bg060", 5, "80_slots_1120")
        assert False, "Expected ValueError for deprecated 80_slots_1120"
    except ValueError:
        pass


def test_zero_forbidden_nr_labels_in_results():
    """No archived CSV may contain legacy NR-Std (b) or 3GPP-20% rows."""
    res_dir = Path(__file__).resolve().parents[1] / "data" / "results"
    for p in sorted(res_dir.glob("*.csv")):
        txt = p.read_text(errors="ignore")
        assert "NR-Std (b)" not in txt and "3GPP-20%" not in txt, f"Forbidden NR label in {p.name}"

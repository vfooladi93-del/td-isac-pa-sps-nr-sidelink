"""Properties of the legacy surrogate and of the superframe helpers."""
import numpy as np
import pytest

from legacy.relay_two_state import two_state
from sim.common import load_config
from sim.superframe import (Q_min_count, Q_min_exact, cyclic_max_gap_slots, feasible, max_integer_gap,
                            pattern_from_tdisac, uniform_pattern)


@pytest.mark.parametrize("a", [0.01, 0.2, 0.7, 0.99])
@pytest.mark.parametrize("p", [0.3, 0.9, 1.0])
def test_legacy_rho_never_below_one(a, p):
    out = two_state([a], [p])
    assert out["rho"][0] == pytest.approx(1 + a * (1 - p) / p)
    assert out["rho"][0] >= 1.0


def test_legacy_delay_bounded_by_tslot_over_p():
    for a in np.linspace(0.001, 1, 50):
        out = two_state([a], [0.95])
        assert out["D_ms"] <= 1.0 / 0.95 + 1e-12


def test_xstar_from_fig1c_violates_C2():
    cfg = load_config()
    x = pattern_from_tdisac(cfg["superframe"]["x_star_tdisac_slots"], 100)
    assert cyclic_max_gap_slots(x) == 22
    assert not feasible(x, 20.0, 1.0)
    xf = pattern_from_tdisac(cfg["superframe"]["fixed_split_tdisac_slots"], 100)
    assert cyclic_max_gap_slots(xf) == 5 and feasible(xf, 20.0, 1.0)


def test_qmin_and_quantisation():
    assert Q_min_count(100, 20) == 5
    assert max_integer_gap(20, 1) == 20
    assert Q_min_exact(100, 20, 1) == 5
    assert Q_min_exact(100, 0.5, 1) is None          # empty feasible set detected
    assert Q_min_exact(100, 7.5, 1) == 15            # floor(7.5) = 7 -> ceil(100/7)


def test_uniform_pattern_counts():
    for Q in [5, 8, 20, 33]:
        x = uniform_pattern(Q, 100)
        assert (x == 0).sum() == Q

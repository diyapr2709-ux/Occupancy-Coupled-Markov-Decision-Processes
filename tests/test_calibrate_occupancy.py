"""The grid fit recovers parameters that generated a noiseless yearly panel, and the panel builder enforces its rules."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script():
    sys.path.insert(0, str(ROOT / "experiments" / "data"))
    try:
        import calibrate_occupancy
    finally:
        sys.path.remove(str(ROOT / "experiments" / "data"))
    return calibrate_occupancy


@pytest.mark.parametrize("lam,delay,kappa_index,delta_index", [(0.7, 1, 20, 14), (0.9, 0, 25, 20)])
def test_noiseless_panel_is_recovered_on_the_grid(lam, delay, kappa_index, delta_index):
    cal = _script()
    kappa, delta = cal.RATE_GRID[kappa_index], cal.RATE_GRID[delta_index]
    rng = np.random.default_rng(1)
    shares = np.clip(0.2 + 0.15 * np.sin(np.arange(16) / 2.0) + rng.normal(0, 0.03, 16), 0.02, 0.98)
    mu = cal.occupancy_path(shares, lam, delay)
    resistant = np.concatenate([[0.05], cal.simulate(0.05, mu, np.array([kappa]), np.array([delta]))[:, 0]])
    k, d = cal.rate_pairs()
    fitted = cal.fit_panel(shares, resistant, k, d, np.random.default_rng(0), n_boot=5)
    assert fitted["identified"] == {"lam": lam, "delay_years": delay, "kappa": kappa, "delta": delta}
    assert fitted["fit"]["sse"] == pytest.approx(0.0, abs=1e-20)
    assert fitted["bootstrap"]["kappa_interval"] == [kappa, kappa]


def test_occupancy_path_matches_the_core_recursion_with_steady_prehistory():
    cal = _script()
    shares = np.array([0.3, 0.5, 0.1, 0.4])
    mu = cal.occupancy_path(shares, 0.6, delay=1)
    expected, m = [], 0.3
    for t in range(4):
        m = 0.6 * m + 0.4 * (shares[t - 1] if t >= 1 else 0.3)
        expected.append(m)
    np.testing.assert_allclose(mu, expected)


def test_rate_pairs_respect_the_simplex_constraint():
    cal = _script()
    kappa, delta = cal.rate_pairs()
    assert np.all(kappa + delta <= 1.0) and len(kappa) < len(cal.RATE_GRID) ** 2


def test_build_panels_needs_a_consecutive_run_and_a_mapped_group():
    cal = _script()
    years = list(range(2013, 2023))
    shares = {("AT", "community", "J01M"): {y: 0.1 for y in years}}
    full = {("AT", "Escherichia coli", "Fluoroquinolones"): {y: (0.2, 100) for y in years}}
    gap = {("AT", "Escherichia coli", "Fluoroquinolones"): {y: (0.2, 100) for y in years if y != 2017}}
    unmapped = {("AT", "Escherichia coli", "Aminoglycosides"): {y: (0.2, 100) for y in years}}
    assert len(cal.build_panels(shares, full, ("community",))) == 1
    assert cal.build_panels(shares, full, ("hospital",)) == []
    assert cal.build_panels(shares, gap, ("community",)) == []
    assert cal.build_panels(shares, unmapped, ("community",)) == []


def test_load_shares_requires_every_level3_group_in_the_denominator():
    cal = _script()
    rows = [{"country_code": "AT", "sector": "community", "year": "2013", "atc_group": g, "ddd_per_1000_inh_per_day": "1.0"}
            for g in cal.J01_LEVEL3]
    shares = cal.load_shares(rows)
    assert shares[("AT", "community", "J01M")][2013] == pytest.approx(1 / 7)
    assert cal.load_shares(rows[:-1]) == {}

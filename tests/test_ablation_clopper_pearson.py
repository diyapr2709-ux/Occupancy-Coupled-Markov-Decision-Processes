"""figures/ablation_horizon_shift.py's Clopper-Pearson bounds, checked independently: against the incomplete-beta implementation of
experiments/score_line_b.py, against published values, and against the bounds stored in the horizon-shift calibration output."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "runs" / "ablation" / "2026-11-28-horizon-shift-calibration.json"


def _module(folder: str, name: str):
    sys.path.insert(0, str(ROOT / folder))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(ROOT / folder))


def test_the_binomial_tail_bisection_agrees_with_the_incomplete_beta_quantiles():
    ablation = _module("figures", "ablation_horizon_shift")
    beta = _module("experiments", "score_line_b")
    for n in (1, 5, 10, 40, 200, 2000):
        for k in sorted({0, 1, n // 3, n // 2, n - 1, n}):
            assert ablation.clopper_pearson(k, n) == pytest.approx(beta.clopper_pearson(k, n), abs=1e-9)


def test_published_values():
    ablation = _module("figures", "ablation_horizon_shift")
    assert ablation.clopper_pearson(0, 10)[1] == pytest.approx(0.3085, abs=5e-5)  # 1 - 0.025 ** (1 / 10)
    assert ablation.clopper_pearson(10, 10)[0] == pytest.approx(0.6915, abs=5e-5)
    assert ablation.clopper_pearson(5, 10) == pytest.approx([0.1871, 0.8129], abs=5e-5)


def test_the_stored_calibration_bounds_are_the_bounds_of_their_counts():
    if not CALIBRATION.is_file():
        pytest.skip(f"{CALIBRATION} is not present")
    ablation = _module("figures", "ablation_horizon_shift")
    stored = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    n, pairs = stored["replicates"], []

    def walk(node):
        if isinstance(node, dict):
            pairs.extend((node[count], node[bound]) for count, bound in (("count", "clopper_pearson_95"), ("U_count", "U_clopper_pearson_95")) if count in node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(stored)
    assert pairs
    for count, bound in pairs:
        assert ablation.clopper_pearson(count, n) == pytest.approx(bound, abs=1e-12)

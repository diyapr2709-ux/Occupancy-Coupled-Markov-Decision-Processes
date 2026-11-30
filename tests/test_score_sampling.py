"""experiments/score_sampling.py on synthetic long-run reports: the three verdicts, the no-effect reading, the ratio of
sums, the per-cell guard and Bonferroni bounds, the preregistered-grid checks, and the refusals."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _module():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__("score_sampling")
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def sc():
    return _module()


def _report(preds, scale, spread, n=10, horizon="long-run"):
    jitter = np.tile([1.0, -1.0], n // 2)  # mean exactly 0 per cell
    cells = [{"class_sizes": [2, 2], "kappa": 0.1, "delta": 0.05, "lam": 0.8, "delay": 1, "prediction": p,
              "gap_conditional_values": list(scale * p + spread * abs(p) * jitter)} for p in preds]  # fmt: skip
    return {"args": {"horizon": horizon, "policy": "stationary"}, "policy_seeds": list(range(n)), "cells": cells}


def test_a_gap_equal_to_the_prediction_passes(sc):
    out = sc.score(_report([-1e-3, -2e-3], scale=1.0, spread=0.01))
    assert out["verdict"] == "pass" and out["rho_mean"] == pytest.approx(1.0)
    assert out["cells_with_upper_bound_below_zero"] == 2


def test_the_wrong_sign_fails_and_no_effect_is_its_own_reading(sc):
    wrong = sc.score(_report([-1e-3, -2e-3], scale=-1.0, spread=0.01))
    assert wrong["verdict"] == "fail" and not wrong["equivalent_to_no_effect"]
    none = sc.score(_report([-1e-3, -2e-3], scale=0.0, spread=0.01))
    assert none["verdict"] == "fail" and none["equivalent_to_no_effect"]


def test_a_noisy_or_borderline_gap_is_inconclusive(sc):
    assert sc.score(_report([-1e-3], scale=1.0, spread=1.0))["verdict"] == "inconclusive"
    assert sc.score(_report([-1e-3], scale=0.95, spread=0.01))["verdict"] == "inconclusive"  # straddles 1 - M


def test_verdict_boundaries(sc):
    assert sc.MARGIN == 0.05 and sc.CELL_BAND == 0.15
    assert sc.verdict(0.95, 1.05) == "pass"
    assert sc.verdict(0.5, 0.94) == "fail" and sc.verdict(1.06, 1.3) == "fail"
    assert sc.verdict(0.94, 1.0) == "inconclusive"


def test_a_cell_off_the_band_fails_a_pooled_pass(sc):
    preds = [-1e-2] * 9 + [-1e-4]
    rep = _report(preds, scale=1.0, spread=0.01)
    rep["cells"][-1]["gap_conditional_values"] = list(np.array(rep["cells"][-1]["gap_conditional_values"]) * 0.5)  # half the predicted size
    out = sc.score(rep)
    assert out["pooled_verdict"] == "pass" and out["cells_off"] == 1 and out["verdict"] == "fail"


def test_a_noisy_cell_is_not_off(sc):
    rep = _report([-1e-2, -1e-4], scale=1.0, spread=0.01)
    rep["cells"][-1]["gap_conditional_values"] = list(-1e-4 + 1e-3 * np.tile([1.0, -1.0], 5))  # wide, but its interval holds 1
    out = sc.score(rep)
    assert out["cells_off"] == 0


def test_refuses_a_report_off_the_preregistered_grid(sc):
    rep = _report([-1e-3, -2e-3], 1.0, 0.01)
    assert sc.score(rep, expect_cells=2, expect_replicates=10)["verdict"] == "pass"
    with pytest.raises(ValueError):
        sc.score(rep, expect_cells=24)
    with pytest.raises(ValueError):
        sc.score(rep, expect_replicates=40)


def test_rho_is_a_ratio_of_sums(sc):
    rep = _report([-1e-3, -1e-6], scale=1.0, spread=0.0)
    rep["cells"][1]["gap_conditional_values"] = [5e-6] * 10  # a tiny cell with the wrong sign barely moves the pooled ratio
    out = sc.score(rep)
    assert out["rho_mean"] == pytest.approx((-1e-3 + 5e-6) / (-1e-3 - 1e-6))


def test_refuses_episodic_reports_and_malformed_cells(sc):
    with pytest.raises(ValueError):
        sc.score(_report([-1e-3], 1.0, 0.01, horizon="episodic"))
    rep = _report([-1e-3], 1.0, 0.01)
    rep["cells"][0]["gap_conditional_values"] = rep["cells"][0]["gap_conditional_values"][:-1]
    with pytest.raises(ValueError):
        sc.score(rep)
    with pytest.raises(ValueError):
        sc.score(_report([0.0], 1.0, 0.01))


def test_command_line_prints_the_verdict_first(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_report([-1e-3, -2e-3], 1.0, 0.01) | {"tier": "dev", "prereg_slug": None, "prereg_sha256": None}))
    done = subprocess.run([sys.executable, str(EXPERIMENTS / "score_sampling.py"), str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == "verdict: pass"

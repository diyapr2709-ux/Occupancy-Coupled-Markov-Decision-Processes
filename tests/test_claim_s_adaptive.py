"""experiments/claim_s_adaptive.py: the closed-loop second-order form reduces to the proof note's G2 at beta = 0, the
quarter update matches MeanFieldModel.simulate, the mean execution is the mean map with a stable fixed point, and the
scorer's rules on synthetic reports. No test computes a gap on a cell of the adaptive cell file."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def ca():
    return _module("claim_s_adaptive")


@pytest.fixture(scope="module")
def cf():
    return _module("claim_s_fresh")


TD4 = ([[1.0, 0.4], [0.4, 1.0]], [0.7, 0.3], 0.1, 0.05)
BROAD = ([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, 0.3, 1.0], [0.6, 0.6, 0.6]], [0.3, 0.3, 0.2, 0.2], 0.09, 0.05)


@pytest.mark.parametrize("instance", [TD4, BROAD])
@pytest.mark.parametrize("lam,delay", [(0.3, 0), (0.7, 1), (0.5, 2)])
def test_beta_zero_reduces_to_the_open_loop_second_order_form(ca, cf, instance, lam, delay):
    C, p, k, d = instance
    got = ca.second_order_closed_loop(ca.Model(C, p, k, d, lam, delay, 0.0))["G2_cl"]
    M = len(C[0])
    ref = cf.second_order_parts(np.array(C), np.array(p), np.full(M, k), np.full(M, d), lam)["G2"]
    assert abs(got - ref) <= 5e-4 * abs(ref)


def test_policy_at_beta_zero_is_the_mix_and_normalises(ca):
    C, p, k, d = TD4
    m0, m3 = ca.Model(C, p, k, d, 0.5, 1, 0.0), ca.Model(C, p, k, d, 0.5, 1, 3.0)
    r = np.array([[0.2, 0.4], [0.5, 0.1]])
    np.testing.assert_allclose(m0.policy(r), np.tile(p, (2, 1)), atol=1e-15)
    q = m3.policy(r)
    np.testing.assert_allclose(q.sum(-1), 1.0, atol=1e-15)
    assert q[0, 0] > p[0]  # drug 0 fails less at r = (0.2, 0.4), so use-when-low tilts towards it


def test_the_quarter_update_matches_the_mean_field_model(ca):
    import torch

    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel, MeanFieldState

    C, p, k, d = BROAD
    lam, delay = 0.6, 1
    model = MeanFieldModel(ToyConfig(cross_resistance=tuple(map(tuple, C)), kappa=k, delta=d, lam=lam, delay=delay))
    m = ca.Model(C, p, k, d, lam, delay, 3.0)
    rng = np.random.default_rng(np.random.SeedSequence(0, spawn_key=(11,)))
    r0 = rng.uniform(0.0, 0.5, 3)
    z = m.state(r0, np.array(p))
    state = MeanFieldState(torch.from_numpy(r0.copy()), torch.tensor(p, dtype=torch.float64), (torch.tensor(p, dtype=torch.float64),))
    draws = rng.integers(0, 4, 12)
    shares = np.eye(4)[draws]
    _, rs, _ = model.simulate(torch.from_numpy(shares), state)
    for share in shares:
        z = m.quarter(z, share)
    np.testing.assert_allclose(z[:3], rs[-1].numpy(), atol=1e-14)
    z_mean, state = m.state(r0, np.array(p)), MeanFieldState(torch.from_numpy(r0.copy()), torch.tensor(p, dtype=torch.float64), (torch.tensor(p, dtype=torch.float64),))
    for _ in range(10):
        share = m.policy(z_mean[:3])
        _, _, state = model.simulate(torch.from_numpy(share[None]), state)
        z_mean = m.mean_map(z_mean)
    np.testing.assert_allclose(z_mean[:3], state.resistance.numpy(), atol=1e-14)


def test_the_fixed_point_is_fixed_and_stable(ca):
    C, p, k, d = TD4
    m = ca.Model(C, p, k, d, 0.5, 1, 5.0)
    fp = ca.fixed_point(m)
    np.testing.assert_allclose(m.mean_map(fp["z"]), fp["z"], atol=1e-13)
    assert fp["spectral_radius"] < 1.0


def test_the_closed_loop_form_against_a_short_monte_carlo(ca):
    """Finite-difference second-order form against the simulator on a non-cell instance with fast rates (dev seeds 0-39)."""
    C, p, k, d = [[1.0, 0.0], [0.0, 1.0]], [0.6, 0.4], 0.2, 0.1
    m = ca.Model(C, p, k, d, 0.6, 1, 6.0)
    so = ca.second_order_closed_loop(m)
    u = np.stack([ca.uniforms(s, 99, 22000) for s in range(40)])
    out = ca.long_run(m, np.asarray(so["z_star"]), u, 2000, 20000)
    g = np.asarray(out["gap"])
    half = 3.0 * g.std(ddof=1) / np.sqrt(len(g))
    assert abs(g.mean() - so["G2_cl"]) <= half + 0.3 * abs(so["G2_cl"])


def _predictions(n=6):
    cells = []
    for i in range(n):
        cells.append({"id": f"c{i}", "instance": "X", "beta": 0.0 if i == 0 else 3.0, "lam": 0.5, "control": i == 0, "one_hot": True, "G2_cl": -1e-4 if i < 3 else 1e-4,
                      "predicted_sign": -1 if i < 3 else 1, "sign_powered": i > 0, "accuracy_powered": i > 0, "reversal": i >= 3})  # fmt: skip
    return {"family_alpha": 0.05, "resolved_share": 0.75, "cell_band": 0.15, "cells": cells}


def _report(predictions, scale=None):
    rng = np.random.default_rng(0)
    out = []
    for c in predictions["cells"]:
        centre = (scale or {}).get(c["id"], 1.0) * c["G2_cl"]
        out.append({"id": c["id"], "gap_values": (centre * (1 + 0.001 * rng.standard_normal(100))).tolist()})
    return {"cells": out}


def test_score_rules(ca):
    preds = _predictions()
    out = ca.score(_report(preds), preds)
    assert out["K"] == "pass" and out["S"] == "pass" and out["A"] == "pass" and len(out["reversals"]) == 3
    assert ca.score(_report(preds, {"c4": -1.0}), preds)["S"] == "fail"
    assert ca.score(_report(preds, {"c2": 2.0}), preds)["A"] == "fail"
    assert ca.score(_report(preds, {"c0": -1.0}), preds)["K"].startswith("CODE ERROR")


def test_simulate_refuses_other_tiers(tmp_path):
    run = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_s_adaptive.py"), "simulate", "--predictions", str(tmp_path / "x.json"), "--tier", "val"],
                         cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 2 and "dev seeds only" in run.stderr

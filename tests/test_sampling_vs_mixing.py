"""experiments/sampling_vs_mixing.py: the second-order prediction's sign and lam shape, its agreement with the Monte Carlo
at a small rate for several delays, the free within-class draw, the episodic and closed-loop paths, and the refusals."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _module():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__("sampling_vs_mixing")
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def sm():
    return _module()


def test_prediction_is_zero_without_memory_negative_with_it_and_hump_shaped(sm):
    q = np.array([0.5, 0.5])
    gaps = [sm.second_order_gap(q, 0.1, 0.05, lam) for lam in (0.0, 0.3, 0.6, 0.8, 0.95, 0.999)]
    assert gaps[0] == 0.0
    assert all(g < 0 for g in gaps[1:])
    peak = int(np.argmin(gaps))
    assert 0 < peak < len(gaps) - 1  # largest in magnitude at an interior lam, falling back toward 0 as lam -> 1


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_long_run_monte_carlo_matches_the_prediction_at_a_small_rate(sm, delay):
    q = np.array([0.5, 0.5])
    model = sm._model((2, 2), 0.05, 0.05, 0.6, delay)
    out = sm.long_run(model, sm.drug_mix((2, 2), q), list(range(10)), burn_in=500, window=20000)
    gap, se = out["conditional"].mean(), out["conditional"].std(ddof=1) / np.sqrt(10)
    pred = sm.second_order_gap(q, 0.05, 0.05, 0.6)
    assert abs(gap - pred) < 4 * se + 0.05 * abs(pred)


def test_long_run_without_memory_has_no_gap(sm):
    model = sm._model((2, 2), 0.1, 0.05, 0.0, 1)
    out = sm.long_run(model, sm.drug_mix((2, 2), np.array([0.5, 0.5])), list(range(10)), burn_in=200, window=5000)
    se = out["conditional"].std(ddof=1) / np.sqrt(10)
    assert abs(out["conditional"].mean()) < 4 * se


def test_the_draw_within_a_class_changes_no_trajectory(sm):
    model = sm._model((3, 2), 0.1, 0.05, 0.8, 1)
    rng = np.random.default_rng(0)
    classes = rng.integers(0, 2, size=(4, 300))
    first = np.where(classes == 0, 0, 3)
    within = np.where(classes == 0, rng.integers(0, 3, size=classes.shape), 3 + rng.integers(0, 2, size=classes.shape))
    as_share = lambda idx: torch.nn.functional.one_hot(torch.from_numpy(idx), 5).to(torch.float64)  # noqa: E731
    f_first, r_first, _ = model.simulate(as_share(first))
    f_within, r_within, _ = model.simulate(as_share(within))
    # the occupancy is drug-indexed, so mu @ C sums the same class mass in a different order: equal up to rounding
    assert torch.allclose(f_first, f_within, rtol=0, atol=1e-12) and torch.allclose(r_first, r_within, rtol=0, atol=1e-12)


def test_episodic_stationary_policy_mixed_path_equals_the_model_on_the_mix(sm):
    model = sm._model((2, 2), 0.1, 0.05, 0.8, 1)
    p = sm.drug_mix((2, 2), np.array([0.5, 0.5]))
    out = sm.episodic(model, sm.stationary_policy(p), list(range(4)), quarters=40)
    fails, _, _ = model.simulate(torch.from_numpy(p).expand(1, 40, -1))
    assert out["mixed_failure"] == pytest.approx(float(fails.mean()), abs=1e-15)
    assert out["conditional"].shape == (4,) and np.isfinite(out["conditional"]).all()


def test_softmax_at_zero_beta_is_the_uniform_stationary_policy(sm):
    model = sm._model((2, 1), 0.1, 0.05, 0.8, 1)
    seeds = list(range(3))
    uniform = sm.episodic(model, sm.stationary_policy(np.full(3, 1 / 3)), seeds, quarters=20)
    soft = sm.episodic(model, sm.softmax_policy(model, 0.0), seeds, quarters=20)
    assert np.allclose(uniform["conditional"], soft["conditional"], atol=1e-14)
    assert uniform["mixed_failure"] == pytest.approx(soft["mixed_failure"], abs=1e-15)


def test_draws_are_one_hot_and_follow_the_distribution(sm):
    q = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64).expand(20000, -1)
    shares = sm._draw(q, np.random.default_rng(1).random(20000))
    assert torch.equal(shares.sum(-1), torch.ones(20000, dtype=torch.float64))
    assert np.allclose(shares.mean(0).numpy(), [0.2, 0.3, 0.5], atol=0.015)


def test_class_masses_default_to_class_size_and_reject_bad_input(sm):
    assert np.allclose(sm.class_masses((3, 1), None), [0.75, 0.25])
    with pytest.raises(ValueError):
        sm.class_masses((3, 1), [1.0, 0.0])
    with pytest.raises(ValueError):
        sm.class_masses((3, 1), [0.5, 0.4])


def _run(*args, cwd):
    return subprocess.run([sys.executable, str(EXPERIMENTS / "sampling_vs_mixing.py"), *args], cwd=cwd, capture_output=True, text=True)


def test_refuses_a_test_launch_without_a_committed_preregistration_and_mismatched_options(tmp_path):
    assert "--prereg" in _run("--tier", "test", "--platform", "x", cwd=tmp_path).stderr
    assert _run("--tier", "test", "--platform", "x", "--prereg", str(tmp_path / "missing.yaml"), cwd=tmp_path).returncode != 0
    assert _run("--tier", "val", cwd=tmp_path).returncode != 0  # val needs --platform
    assert _run("--tier", "dev", "--class-sizes", "2", "2", "--instances", "2,2", cwd=tmp_path).returncode != 0
    assert _run("--tier", "dev", "--instances", "2,2", "2,2", cwd=tmp_path).returncode != 0
    assert _run("--tier", "dev", "--instances", "3", cwd=tmp_path).returncode != 0
    assert _run("--tier", "dev", "--policy", "softmax", "--betas", "1", cwd=tmp_path).returncode != 0  # long-run softmax
    assert _run("--tier", "dev", "--betas", "1", cwd=tmp_path).returncode != 0  # betas without softmax
    assert _run("--tier", "dev", "--horizon", "episodic", "--policy", "softmax", cwd=tmp_path).returncode != 0  # no betas
    assert not (tmp_path / "runs").exists()


def test_writes_a_launch_record_and_a_report(tmp_path):
    out = tmp_path / "out"
    done = _run("--tier", "dev", "--lams", "0.8", "--replicates", "3", "--burn-in", "50", "--window", "500", "--out", str(out), cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    (record,) = (out / "launches").glob("sampling_*.json")
    (report,) = out.glob("sampling_*.json")
    rep = json.loads(report.read_text())
    assert json.loads(record.read_text())["launch_id"] == rep["launch_id"]
    assert rep["policy_seeds"] == [0, 1, 2] and len(rep["cells"]) == 1
    cell = rep["cells"][0]
    assert cell["prediction"] < 0 and len(cell["gap_conditional_values"]) == 3


def test_several_instances_run_in_one_launch_with_the_same_cells_as_one_at_a_time(tmp_path):
    common = ["--tier", "dev", "--lams", "0.8", "--replicates", "3", "--burn-in", "50", "--window", "300"]
    both = _run(*common, "--instances", "2,2", "3,1", "--out", str(tmp_path / "both"), cwd=tmp_path)
    one = _run(*common, "--class-sizes", "3", "1", "--out", str(tmp_path / "one"), cwd=tmp_path)
    assert both.returncode == 0 and one.returncode == 0, both.stderr + one.stderr
    (rb,) = (tmp_path / "both").glob("sampling_*.json")
    (ro,) = (tmp_path / "one").glob("sampling_*.json")
    cells_b, cells_o = json.loads(rb.read_text())["cells"], json.loads(ro.read_text())["cells"]
    assert [c["class_sizes"] for c in cells_b] == [[2, 2], [3, 1]]
    assert cells_b[1] == cells_o[0]
    rep = json.loads(rb.read_text())
    assert rep["tier"] == "dev" and rep["prereg_slug"] is None and rep["prereg_sha256"] is None

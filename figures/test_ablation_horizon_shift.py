"""Checks of figures/ablation_horizon_shift.py on synthetic inputs only; no report under runs/ is read.

    .venv/Scripts/python -m pytest -q figures/test_ablation_horizon_shift.py

pyproject.toml sets testpaths to tests/, so this file runs only when named by path.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_horizon_shift as ah  # noqa: E402

POLICIES = ("uniform", "greedy", "rotation", "planned-once", "replanned-every-4", "replanned-every-1")


def fake_report(x: np.ndarray, horizon: int, launch_id: str) -> dict:
    """A report whose planned-once minus greedy contrast is exactly x (greedy and the rest are 0)."""
    results = []
    for i, (delay, lam) in enumerate(ah.LINES):
        for j, sigma in enumerate(ah.SIGMAS):
            for policy in POLICIES:
                values = x[i, j] if policy == "planned-once" else np.zeros(ah.EPISODES)
                results.append({"delay": delay, "lam": lam, "sigma": sigma, "policy": policy, "expected_failure_rate": [float(v) for v in values]})
    return {"instance": {"kappa": 0.1, "delta": 0.05, "horizon_quarters": horizon},
            "args": {"class_sizes": [2, 2], "episodes": ah.EPISODES, "tier": "dev"}, "results": results,
            "policies": list(POLICIES), "evaluation_episode_seeds": list(range(ah.EPISODES)), "launch_id": launch_id,
            "git": {"dirty": False, "untracked_code": []}}  # fmt: skip


def linear_lines(crossing_at: float, noise: float, seed: int) -> np.ndarray:
    """Every line's mean contrast is sigma - crossing_at, plus Gaussian episode noise."""
    rng = np.random.default_rng(seed)
    means = np.array(ah.SIGMAS) - crossing_at
    return means[None, :, None] + noise * rng.standard_normal((len(ah.LINES), len(ah.SIGMAS), ah.EPISODES))


DRAWS = ah.boot_draws()[:400]


@pytest.mark.parametrize("measured", [(None, 1), (None, -1), (0.05, 1), (0.1, 1), (0.13, 1), (0.31, 1), (0.4, 1), (0.55, 1)])
@pytest.mark.parametrize("predicted", [(None, 1), (None, -1), (0.02, 1), (0.17, 1), (0.39, 1)])
def test_placement_matches_line_error(measured, predicted):
    expected = ah.SP.line_error(ah.GRID, measured, predicted, ah.BEYOND)
    assert abs(math.log(ah.place(*measured) / ah.place(*predicted))) == expected


def test_stacked_means_equal_the_scorers_per_line_means_bitwise():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((len(ah.LINES), len(ah.SIGMAS), ah.EPISODES))
    for idx in ah.boot_draws()[:50]:
        stacked = x[:, :, idx].mean(axis=2)
        for i in range(len(ah.LINES)):
            assert np.array_equal(stacked[i], x[i][:, idx].mean(axis=1))


def test_measured_lines_and_the_direct_construction_score_identically():
    xa, xb = linear_lines(0.15, 0.01, 1), linear_lines(0.25, 0.01, 2)
    built_a, built_b = ah.contrast_array(fake_report(xa, 40, "a")), ah.contrast_array(fake_report(xb, 20, "b"))
    assert np.array_equal(built_a, xa) and np.array_equal(built_b, xb)
    direct, via = ah.score_pair(xa, xb, DRAWS), ah.score_pair(built_a, built_b, DRAWS)
    assert direct["T"] == via["T"] and direct["T_interval"] == via["T_interval"] and direct["verdict"] == via["verdict"]


def test_a_known_upward_shift_on_every_line_gives_larger():
    result = ah.score_pair(linear_lines(0.15, 0.002, 1), linear_lines(0.3, 0.002, 2), DRAWS)
    assert result["verdict"] == "larger"
    assert result["T"] == pytest.approx(math.log(2), abs=0.02)


def test_identical_reports_give_zero_with_a_zero_interval():
    x = linear_lines(0.15, 0.01, 1)
    result = ah.score_pair(x, x, DRAWS)
    assert result["T"] == 0 and result["T_interval"] == [0.0, 0.0] and result["verdict"] == "not distinguishable"


def test_verdict_branches():
    assert ah.verdict(0.5, 0.1, 1.0) == "larger"
    assert ah.verdict(-0.5, -1.0, -0.1) == "smaller"
    assert ah.verdict(0.5, 0.0, 1.0) == "not distinguishable"  # an endpoint at exactly 0 does not exclude 0
    assert ah.verdict(-0.5, -1.0, 0.0) == "not distinguishable"
    assert ah.verdict(1.5, 0.1, 1.0) == "not distinguishable"  # the point outside its own interval


def _horizon(x40, xh, calibration):
    p40, u40 = ah.placements(x40, DRAWS)
    ph, uh = ah.placements(xh, DRAWS)
    (p40_0, u40_0), (ph_0, uh_0) = ah.placements(x40, None), ah.placements(xh, None)
    return ah.horizon_result(20, x40, xh, p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0, calibration)


def test_the_calibration_and_the_gate_withhold_a_direction_with_their_phrases():
    x40, xh = linear_lines(0.15, 0.002, 1), linear_lines(0.3, 0.002, 2)
    clean = {"withhold": {"larger": False, "smaller": False}}
    assert _horizon(x40, xh, clean)["verdict"] == "larger"
    missing = _horizon(x40, xh, None)
    assert missing["verdict"] == "not distinguishable" and missing["failing_conditions"] == [ah.CONDITION_PHRASES["no_calibration"]]
    withheld = _horizon(x40, xh, {"withhold": {"larger": True, "smaller": False}})
    assert withheld["verdict"] == "not distinguishable" and withheld["failing_conditions"] == [ah.CONDITION_PHRASES["withheld"]]
    noisy = linear_lines(0.3, 0.002, 2)
    noisy = noisy.mean(axis=2, keepdims=True) + 3.0 * (noisy - noisy.mean(axis=2, keepdims=True))
    ratio = _horizon(x40, noisy, clean)
    assert ratio["gate"]["rho_obs"] > 2 and ratio["verdict"] == "not distinguishable"
    assert ratio["failing_conditions"][-1].startswith("the noise ratio at horizon h")


def test_the_gate_ratio_is_rho_when_only_the_noise_is_scaled():
    x = linear_lines(0.15, 0.01, 4)
    mu = x.mean(axis=2, keepdims=True)
    ratio, usable = ah.gate_ratio(x, mu + 2.0 * (x - mu))
    assert usable == 19 and ratio == pytest.approx(2.0)


def test_a_report_given_for_two_horizons_is_refused():
    x = linear_lines(0.15, 0.01, 1)
    same = fake_report(x, 40, "one")
    with pytest.raises(SystemExit):
        ah.check_alike({40: same, 20: dict(same, instance=dict(same["instance"], horizon_quarters=20)), 80: fake_report(x, 80, "two")})


def test_reports_that_differ_in_setup_are_refused():
    x = linear_lines(0.15, 0.01, 1)
    other = fake_report(x, 20, "b")
    other["evaluation_episode_seeds"] = list(range(1, ah.EPISODES + 1))
    with pytest.raises(SystemExit):
        ah.check_alike({40: fake_report(x, 40, "a"), 20: other, 80: fake_report(x, 80, "c")})


def test_the_calibration_draws_follow_the_rules_order_and_reproduce():
    first, second = ah.calibration_draws(), ah.calibration_draws()
    assert [(rho, coupling) for rho, coupling, _ in first] == [(rho, c) for rho in ah.RHOS for c in ah.COUPLINGS if not (c == "same" and rho == 1.0)]
    assert len(first) == 14 and all(d.shape == (ah.REPLICATES, 3, ah.EPISODES) for _, _, d in first)
    rng = np.random.default_rng(ah.CALIBRATION_SEED)
    assert np.array_equal(first[0][2][0, 0], rng.integers(ah.EPISODES, size=ah.EPISODES))
    assert np.array_equal(first[0][2][0, 1], rng.integers(ah.EPISODES, size=ah.EPISODES))
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(first, second))


def test_the_same_coupling_at_rho_1_reproduces_report_a():
    x = linear_lines(0.15, 0.01, 1)
    mu = x.mean(axis=2)
    pis = ah.calibration_draws()[0][2][0]
    xa, xb = ah.synthetic_pair(mu, x - mu[:, :, None], 1.0, "same", pis)
    assert np.array_equal(xa, xb)


@pytest.mark.parametrize("found, expected", [((None, 1), 0.0), ((None, -1), 0.4), ((None, 0), 0.4), ((0.03, 1), 0.03), ((0.27, 1), 0.27)])
def test_unclamped_censors_only_to_the_grid(found, expected):
    assert ah.unclamped(*found) == expected


def _fixed_placements(point_h: float, resampled_h: float):
    """Placement arrays with every line at 0.15 at horizon 40, and at the given values at horizon h."""
    n = len(ah.LINES)
    return (np.full((len(DRAWS), n), 0.15), np.full((len(DRAWS), n), 0.15), np.full(n, 0.15), np.full(n, 0.15),
            np.full((len(DRAWS), n), resampled_h), np.full((len(DRAWS), n), resampled_h), np.full(n, point_h), np.full(n, point_h))  # fmt: skip


def test_a_point_outside_an_excluding_interval_gives_not_distinguishable_with_its_phrase():
    x = linear_lines(0.15, 0.01, 1)
    p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0 = _fixed_placements(point_h=0.15, resampled_h=0.3)
    result = ah.horizon_result(20, x, x, p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0, {"withhold": {"larger": False, "smaller": False}})
    assert result["T_interval_97_5"][0] > 0 and result["T"] == 0
    assert result["verdict"] == "not distinguishable" and result["failing_conditions"][0] == ah.CONDITION_PHRASES["outside"]


def test_too_few_usable_gate_lines_withhold_a_direction_with_its_phrase():
    flat = np.zeros((len(ah.LINES), len(ah.SIGMAS), ah.EPISODES)) + np.random.default_rng(5).standard_normal(ah.EPISODES)
    p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0 = _fixed_placements(point_h=0.3, resampled_h=0.3)
    result = ah.horizon_result(20, flat, flat, p40, u40, p40_0, u40_0, ph, uh, ph_0, uh_0, {"withhold": {"larger": False, "smaller": False}})
    assert result["gate"]["usable_lines"] < ah.GATE_MIN_LINES
    assert result["verdict"] == "not distinguishable" and result["failing_conditions"] == [ah.CONDITION_PHRASES["few_lines"]]


def test_lines_at_the_floor_at_both_horizons_count_as_placed_alike_with_zero_intervals():
    result = _horizon(linear_lines(0.05, 0.001, 1), linear_lines(0.05, 0.001, 2), {"withhold": {"larger": False, "smaller": False}})
    assert result["placed_alike_point_k"] == 20 and result["zero_interval_m"] == 20
    assert result["placement_counts"] == {"at_0.1": 20, "inside": 0, "at_0.4": 0}


def _small_calibration(monkeypatch, tmp_path):
    """Run calibrate on a synthetic horizon-40 report with 2 replicates and 50 resamples; record which horizons it loads."""
    loaded = []

    def fake_load(horizon):
        loaded.append(horizon)
        if horizon != 40:
            raise AssertionError(f"calibrate opened horizon {horizon}")
        return fake_report(linear_lines(0.15, 0.01, 7), 40, "a")

    monkeypatch.setattr(ah, "load_report", fake_load)
    monkeypatch.setattr(ah, "REPLICATES", 2)
    monkeypatch.setattr(ah, "RESAMPLES", 50)
    monkeypatch.setattr(ah, "CALIBRATION_OUT", str(tmp_path / "calibration.json"))
    assert ah.calibrate(2) == 0
    return loaded


def test_calibrate_opens_only_horizon_40_and_its_file_is_accepted_only_if_it_matches(monkeypatch, tmp_path):
    assert _small_calibration(monkeypatch, tmp_path) == [40]
    written = tmp_path / "calibration.json"
    calibration = ah.load_calibration()
    assert calibration is not None and len(calibration["configurations"]) == 14
    tampered = dict(calibration, inputs=dict(calibration["inputs"], R40={"path": "x", "sha256": "0" * 64}))
    written.write_text(ah.json.dumps(tampered), encoding="utf-8")
    assert ah.load_calibration() is None
    written.unlink()
    with pytest.raises(SystemExit):
        ah.load_calibration()


def test_clopper_pearson_is_exact_at_its_bounds_and_symmetric():
    lower, upper = ah.clopper_pearson(50, 2000)
    assert ah.binomial_sf(49, 2000, lower) == pytest.approx(0.025, abs=1e-9)
    assert 1 - ah.binomial_sf(50, 2000, upper) == pytest.approx(0.025, abs=1e-9)
    mirrored = ah.clopper_pearson(1950, 2000)
    assert mirrored[0] == pytest.approx(1 - upper, abs=1e-12) and mirrored[1] == pytest.approx(1 - lower, abs=1e-12)
    assert ah.clopper_pearson(0, 2000)[0] == 0.0

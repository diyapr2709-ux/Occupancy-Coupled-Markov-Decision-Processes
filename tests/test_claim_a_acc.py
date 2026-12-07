"""A-acc: the sigma grid, the kappa-aware nulls, the intersection-union scorer, the power and severity simulation, the known-effect
calibration and the committed-lattice draw.

Every input is synthetic; no file under runs/ is read.
"""

import importlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
E5 = (0.0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8, 1.131, 1.6)
DEV = (0.0, 0.1, 0.2, 0.4)
DELAYS = (0, 1, 2, 4, 8)
LAMS = (0.0, 0.5, 0.8, 0.95)
LINES = tuple((d, lam) for d in DELAYS for lam in LAMS)
CONTRAST = "planned_once_minus_greedy"
KEY = ("kappa", "delta", "horizon", "delay", "lam")


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


def _report(curve, grid=DEV, kappa=0.1, delta=0.05, horizon=40, lines=LINES, episodes=40, spread=0.003, shared=0.0, seed=5, tier="dev") -> dict:
    """A phase report: planned-once minus greedy is curve(delay, lam, sigma) in each cell plus episode noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, shared, episodes)
    results = []
    for delay, lam in lines:
        for s in grid:
            own = rng.normal(0.0, spread, episodes)
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "greedy", "expected_failure_rate": [0.4] * episodes})
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "planned-once",
                            "expected_failure_rate": (0.4 + curve(delay, lam, s) + common + own).tolist()})  # fmt: skip
    return {"args": {"tier": tier}, "instance": {"kappa": kappa, "delta": delta, "horizon_quarters": horizon},
            "evaluation_episode_seeds": list(range(10_000, 10_000 + episodes)), "results": results}  # fmt: skip


def _crossing_curve(sigma_star_of):
    """A contrast that is -0.02 at sigma 0 and crosses 0 at sigma_star_of(delay, lam), linear in sigma."""
    return lambda delay, lam, s: -0.02 + 0.02 * s / sigma_star_of(delay, lam)


def _predictions(rows: dict[tuple, tuple], contrast=CONTRAST, beyond=1) -> dict:
    return {"contrast": contrast, "sign_beyond_crossing": beyond,
            "lines": [{**dict(zip(KEY, k)), "sigma_star": v[0], "sign_at_max_sigma": v[1]} for k, v in sorted(rows.items())]}  # fmt: skip


# ---------------------------------------------------------------- the grid


def test_the_grid_is_half_octave_from_0_025_to_1_6_and_the_margin_a_quarter_octave():
    grid = _module("claim_a_acc_grid")
    assert grid.SIGMA_GRID == E5
    assert (grid.LOW, grid.HIGH) == (0.025, 1.6)
    assert grid.SECONDARY_MARGIN == pytest.approx(math.log(2) / 4)
    assert all(b / a == pytest.approx(math.sqrt(2), rel=0.02) for a, b in zip(E5[1:-1], E5[2:]))
    out = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_a_acc_grid.py")], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["sigmas"] == list(E5)


# ---------------------------------------------------------------- the nulls


def test_n2_scales_the_base_crossing_by_the_square_root_of_the_relaxation_rate_ratio_and_carries_uncrossed_lines():
    nulls = _module("claim_a_acc_nulls")
    base = _report(_crossing_curve(lambda d, lam: 0.2 if d < 8 else 10.0), spread=0.0)  # delay-8 lines never cross on the dev grid
    out = nulls.n2_predictions(base, CONTRAST, 1, [{"kappa": 0.8, "delta": 0.1, "horizon": 40}])
    rows = {tuple(r[k] for k in KEY): (r["sigma_star"], r["sign_at_max_sigma"]) for r in out["lines"]}
    assert len(rows) == 20 and out["null"].startswith("N2")
    for (kappa, delta, horizon, delay, lam), (sigma_star, sign) in rows.items():
        assert (kappa, delta, horizon) == (0.8, 0.1, 40)
        if delay < 8:
            assert sigma_star == pytest.approx(0.2 * math.sqrt(0.9 / 0.15), rel=0.02) and sign == 1
        else:
            assert sigma_star is None and sign == -1
    assert [(c["delay"], c["lam"]) for c in out["carried"]] == [(8, lam) for lam in LAMS]


def test_n1_scales_by_the_square_root_of_the_gap_ratio_places_a_closed_gap_below_and_checks_its_inputs():
    nulls = _module("claim_a_acc_nulls")
    base = _report(_crossing_curve(lambda d, lam: 0.2), spread=0.0)
    setting = [{"kappa": 0.4, "delta": 0.2, "horizon": 40}]
    # a gap four times the base's on delay-0 lines, a closed gap on delay-8 lines, the base's gap elsewhere
    column = _report(lambda d, lam, s: -0.08 if d == 0 else 0.01 if d == 8 else -0.02, grid=(0.0,), kappa=0.4, delta=0.2, spread=0.0)
    out = nulls.n1_predictions(base, [column], CONTRAST, 1, setting)
    rows = {tuple(r[k] for k in KEY): (r["sigma_star"], r["sign_at_max_sigma"]) for r in out["lines"]}
    for (_, _, _, delay, _), (sigma_star, sign) in rows.items():
        if delay == 0:
            assert sigma_star == pytest.approx(0.4, rel=0.02)
        elif delay == 8:
            assert sigma_star is None and sign == 1
        else:
            assert sigma_star == pytest.approx(0.2, rel=0.02)
    assert out["carried"] == []
    with pytest.raises(ValueError, match="dev-tier"):
        nulls.n1_predictions(base, [{**column, "args": {"tier": "test"}}], CONTRAST, 1, setting)
    with pytest.raises(ValueError, match="columns are at"):
        nulls.n1_predictions(base, [column], CONTRAST, 1, [{"kappa": 0.8, "delta": 0.2, "horizon": 40}])
    with pytest.raises(ValueError, match="dev-tier"):
        nulls.n2_predictions({**base, "args": {"tier": "val"}}, CONTRAST, 1, setting)


def test_the_nulls_cli_writes_the_predictions_format(tmp_path):
    base, settings = tmp_path / "base.json", tmp_path / "settings.json"
    base.write_text(json.dumps(_report(_crossing_curve(lambda d, lam: 0.2))))
    settings.write_text(json.dumps({"settings": [{"kappa": 0.2, "delta": 0.2, "horizon": 40}], "sigmas": list(E5)}))
    out = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_a_acc_nulls.py"), "n2", str(base), str(settings), "--contrast", CONTRAST,
                          "--sign-beyond-crossing", "1"], capture_output=True, text=True, check=True)  # fmt: skip
    spec = json.loads(out.stdout)
    assert spec["contrast"] == CONTRAST and len(spec["lines"]) == 20 and all(set(KEY) <= set(r) for r in spec["lines"])
    refused = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_a_acc_nulls.py"), "n1", str(base), str(settings), "--contrast", CONTRAST,
                              "--sign-beyond-crossing", "1"], capture_output=True, text=True)  # fmt: skip
    assert refused.returncode != 0 and "--column" in refused.stderr


# ---------------------------------------------------------------- the scorer


def _lines(report: dict):
    scorer = _module("score_phase_predictions")
    return scorer.measured_lines([report], CONTRAST)


def test_the_population_is_fixed_from_predictions_alone_and_needs_every_predictor_inside():
    acc = _module("claim_a_acc_score")
    grid = np.array(E5)
    keys = [(0.2, 0.2, 40, d, lam) for d, lam in LINES]
    theory = {k: (0.3, 1) for k in keys}
    other = {k: (0.4, 1) for k in keys} | {keys[0]: (None, 1), keys[1]: (None, -1), keys[2]: (0.01, 1), keys[3]: (2.0, 1)}
    pop = acc.population(grid, {"theory": theory, "c": other}, 1)
    assert pop == sorted(keys[4:])
    assert acc.population(grid, {"theory": theory, "c": {k: other[k] for k in keys[:10]}}, 1) == sorted(keys[4:10])  # unpredicted lines drop out
    assert acc.interior(grid, (0.025, 1), 1) is False and acc.interior(grid, (1.6, 1), 1) is False and acc.interior(grid, (0.03, 1), 1) is True


def test_vectorised_errors_equal_the_pinned_scorers_on_every_resample():
    acc, power, scorer, a2 = _module("claim_a_acc_score"), _module("claim_a_power"), _module("score_phase_predictions"), _module("claim_a2_score")
    grid = np.array(E5)
    report = _report(_crossing_curve(lambda d, lam: 0.1 + 0.05 * d + 0.3 * lam), grid=E5, episodes=30, spread=0.01)
    lines, n = _lines(report)
    keys = sorted(lines)
    predicted = np.array([0.2 + 0.01 * i for i in range(len(keys))])
    values = np.stack([lines[k][1] for k in keys])
    counts = power.resample_counts(n, 50, 0)
    means = (values.reshape(len(keys) * len(grid), n) @ counts.T / n).reshape(len(keys), len(grid), -1).transpose(0, 2, 1)
    mine = acc.errors(power.placements(grid, means, 1), predicted)
    for r, idx in enumerate(a2.draws(n, 50, 0)):
        for i, k in enumerate(keys):
            theirs = scorer.line_error(grid, scorer.crossing(grid, lines[k][1][:, idx].mean(axis=1), 1), (predicted[i], 1), 1)
            assert mine[i, r] == pytest.approx(theirs, abs=1e-12)


def _rule_set(theory_rows, factor_v1=1.0 / 0.75, factor_v2=0.8, n1=2.0, n2=3.0):
    scale = lambda f: {k: (None if v[0] is None else v[0] * f, v[1]) for k, v in theory_rows.items()}
    return {"gain_x0.75": scale(factor_v1), "gain_x1.25": scale(factor_v2), "N1": scale(n1), "N2": scale(n2)}


def test_an_exact_theory_beats_distant_comparators_and_a_tie_with_any_comparator_fails():
    acc = _module("claim_a_acc_score")
    grid = np.array(E5)
    truth = lambda d, lam: 0.15 + 0.05 * d / 8 + 0.1 * lam
    report = _report(_crossing_curve(truth), grid=E5, kappa=0.2, delta=0.2, episodes=60, spread=0.004)
    lines, n = _lines(report)
    theory = {k: (truth(k[3], k[4]), 1) for k in lines}
    comparators = _rule_set(theory)
    reported = {"no_fold": {k: (v[0] * 1.02, 1) for k, v in theory.items()}, "N0": {k: (0.3, 1) for k in theory}}
    out = acc.score(lines, n, grid, theory, comparators, reported, 1, resamples=300, seed=0)
    assert out["verdict"] == "pass" and out["failure_modes"] == [] and out["population_size"] == 20
    assert all(c["beaten"] and c["D_upper_one_sided"] < 0 and c["D"] < 0 for c in out["comparators"].values())
    assert set(out["reported"]) == {"no_fold", "N0"} and out["E"]["theory"] < out["E"]["gain_x0.75"]
    assert out["E_theory_within_margin"] is True and out["secondary_margin"] == pytest.approx(math.log(2) / 4)
    assert out["censoring_measured_on_population"]["inside"] == 20
    tied = acc.score(lines, n, grid, theory, {**comparators, "N1": dict(theory)}, {}, 1, resamples=300, seed=0)
    assert tied["verdict"] == "fail" and tied["comparators"]["N1"]["D"] == 0 and tied["comparators"]["N1"]["status"] == "lost"
    assert tied["failure_modes"] == ["the closure adds nothing over the noise-free gap and a generic noise law"]
    crude = acc.score(lines, n, grid, {k: (v[0] * 1.5, 1) for k, v in theory.items()}, comparators, {}, 1, resamples=300, seed=0)
    assert crude["verdict"] == "fail" and "25%" in crude["failure_modes"][0]


def test_the_scorer_refuses_a_grid_mismatch_and_an_empty_population():
    acc = _module("claim_a_acc_score")
    report = _report(_crossing_curve(lambda d, lam: 0.2), grid=E5[:8], episodes=10)
    lines, n = _lines(report)
    theory = {k: (0.2, 1) for k in lines}
    with pytest.raises(ValueError, match="not the settings grid"):
        acc.score(lines, n, np.array(E5), theory, _rule_set(theory), {}, 1, resamples=20)
    with pytest.raises(ValueError, match="population is empty"):
        acc.score(lines, n, np.array(E5[:8]), {k: (None, 1) for k in lines}, _rule_set(theory), {}, 1, resamples=20)


def test_the_population_command_prints_the_lines_and_a_hash_without_any_report(tmp_path):
    acc = _module("claim_a_acc_score")
    keys = [(0.2, 0.2, 40, d, lam) for d, lam in LINES]
    files = {}
    for name, factor in (("theory", 1.0), ("gain_x0.75", 1.3), ("gain_x1.25", 0.8), ("N1", 1.5), ("N2", 2.0)):
        rows = {k: (0.3 * factor, 1) for k in keys} | {keys[0]: (None, -1)}
        (tmp_path / f"{name}.json").write_text(json.dumps(_predictions(rows)))
        files[name] = tmp_path / f"{name}.json"
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"settings": [{"kappa": 0.2, "delta": 0.2, "horizon": 40}], "sigmas": list(E5)}))
    cmd = [sys.executable, str(EXPERIMENTS / "claim_a_acc_score.py"), "population", str(files["theory"]), "--settings", str(settings)]
    for name in acc.RULE:
        cmd += ["--comparator", f"{name}={files[name]}"]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    assert out["population_size"] == 19 and len(out["population_sha256"]) == 64
    assert out["interior_by_predictor"]["theory"] == 19 and out["interior_by_predictor"]["N2"] == 19
    missing = subprocess.run(cmd[:-2], capture_output=True, text=True)
    assert missing.returncode != 0 and "exactly" in missing.stderr


# ---------------------------------------------------------------- the power and severity simulation


def test_curves_interpolate_in_log_sigma_and_variants_keep_the_noise_free_value():
    power = _module("claim_a_acc_power")
    source, target = np.array((0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)), np.array(E5)
    curve = np.array([-0.02] + [-0.02 + 0.03 * math.log2(s / 0.025) for s in source[1:]])  # linear in log sigma
    out = power.log_interp(source, curve, target)
    assert out[0] == -0.02
    np.testing.assert_allclose(out[1:], [-0.02 + 0.03 * math.log2(s / 0.025) for s in target[1:]], atol=1e-9)  # exact, extrapolation included
    variant = power.variant_curve(out, 0.02, 0.75)
    assert variant[0] == pytest.approx(-0.02) and np.allclose(variant - (-0.02), 0.75 * (out + 0.02))
    shifted = power.shifted_curve(target, out, 2.0)
    scorer = _module("score_phase_predictions")
    # the scorer interpolates the crossing linearly in sigma between grid points, so a log-sigma shift is exact only to that interpolation
    assert power.placed_prediction(target, scorer.crossing(target, shifted, 1), 1) == pytest.approx(
        2.0 * power.placed_prediction(target, scorer.crossing(target, out, 1), 1), rel=5e-3)
    with pytest.raises(ValueError, match="start at 0"):
        power.log_interp(source[1:], curve[1:], target)


def test_spreads_follow_the_maps_cell_sds_and_differ_only_beyond_its_largest_sigma():
    power = _module("claim_a_acc_power")
    report = _report(lambda d, lam, s: 0.0, episodes=4000, spread=0.0)
    rng = np.random.default_rng(3)
    for row in report["results"]:  # planned-once noise with SD 0.05 + sigma, the same for every line
        if row["policy"] == "planned-once":
            row["expected_failure_rate"] = (0.4 + rng.normal(0.0, 0.05 + row["sigma"], 4000)).tolist()
    lines, _ = _lines(report)
    grid = np.array(E5)
    hold, linear = power.spreads(lines, grid, "hold"), power.spreads(lines, grid, "linear")
    sd_hold, sd_linear = hold[(0, 0.0)], linear[(0, 0.0)]
    inside = grid <= 0.4
    np.testing.assert_allclose(sd_hold[inside], sd_linear[inside])
    np.testing.assert_allclose(sd_hold[inside], 0.05 + grid[inside], rtol=0.08)
    assert np.allclose(sd_hold[~inside], sd_hold[grid == 0.4])
    np.testing.assert_allclose(sd_linear[~inside], 0.05 + grid[~inside], rtol=0.08)
    with pytest.raises(ValueError, match="spread model"):
        power.spreads(lines, grid, "quadratic")


def test_noise_has_the_cell_spreads_and_the_common_episode_correlation():
    power = _module("claim_a_acc_power")
    sd = np.array([[0.01, 0.02, 0.04], [0.03, 0.05, 0.08]])
    draw = power.noise(np.random.default_rng(0), sd, 0.25, 200_000)
    np.testing.assert_allclose(draw.std(axis=2), sd, rtol=0.02)
    corr = np.corrcoef(draw.reshape(6, -1))
    assert np.allclose(corr[~np.eye(6, dtype=bool)], 0.25, atol=0.02)


def _table(settings, truth, gap=0.02):
    """Stage-3 rows: C linear in log sigma from -gap at sigma 0, crossing at truth(delay, lam) on the 7-sigma grid."""
    rows = []
    for kappa, delta, horizon in settings:
        for d, lam in LINES:
            c = [-gap] + [gap * math.log(s / truth(d, lam)) / math.log(2) for s in (0.025, 0.05, 0.1, 0.2, 0.4, 0.8)]
            c[0] = c[1] - (c[2] - c[1])  # keep the noise-free value consistent with the log-linear curve
            rows.append({"kappa": kappa, "delta": delta, "horizon": horizon, "delay": d, "lam": lam, "C": c, "G0": -c[0],
                         "nofold": min(max(truth(d, lam) * 1.03, 0.025), 0.8), "sign": 1, "pred": truth(d, lam), "placed": truth(d, lam)})  # fmt: skip
    return rows


def test_design_lines_place_the_theory_exactly_and_its_variants_by_their_own_curves():
    power, scorer = _module("claim_a_acc_power"), _module("score_phase_predictions")
    grid = np.array(E5)
    truth = lambda d, lam: 0.1 * 2 ** (d / 8 + lam)
    base_map = _report(_crossing_curve(lambda d, lam: 0.2), spread=0.0)
    base_lines, _ = _lines(base_map)
    base = power.base_crossings(base_lines, 1)
    world = power.design_lines(_table([(0.4, 0.2, 40)], truth), [(0.4, 0.2, 40)], grid, base, (0.1, 0.05, 40), 1)
    assert world["curves"]["theory"].shape == (20, len(E5)) and set(world["placed"]) == {"theory", "gain_x0.75", "gain_x1.25", "N2", "no_fold"}
    for i, key in enumerate(world["keys"]):
        want = truth(key[3], key[4])
        assert world["placed"]["theory"][i] == pytest.approx(want, rel=2e-2)  # the scorer's crossing is linear in sigma between grid points
        assert world["placed"]["no_fold"][i] == pytest.approx(want * 1.03, rel=1e-6)
        assert world["placed"]["N2"][i] == pytest.approx(0.2 * math.sqrt(0.6 / 0.15), rel=0.02)
        for name, scale in power.GAINS.items():
            crossing = scorer.crossing(grid, world["curves"][name][i], 1)
            assert world["placed"][name][i] == pytest.approx(power.placed_prediction(grid, crossing, 1))
            assert world["curves"][name][i][0] == pytest.approx(world["curves"]["theory"][i][0])
    assert (world["placed"]["gain_x0.75"] > world["placed"]["theory"]).all() and (world["placed"]["gain_x1.25"] < world["placed"]["theory"]).all()
    with pytest.raises(ValueError, match="no stage-3 row"):
        power.design_lines(_table([(0.4, 0.2, 40)], truth), [(0.8, 0.2, 40)], grid, base, (0.1, 0.05, 40), 1)


def test_n1_placements_rescale_carry_or_place_below():
    power = _module("claim_a_acc_power")
    grid = np.array(E5)
    base = [{"sigma_star": 0.2, "sign": 1, "gap": 0.02, "gap_sd": 0.001}, {"sigma_star": None, "sign": -1, "gap": 0.02, "gap_sd": 0.001},
            {"sigma_star": 0.2, "sign": 1, "gap": 0.0, "gap_sd": 0.001}, {"sigma_star": 0.2, "sign": 1, "gap": 0.02, "gap_sd": 0.001}]  # fmt: skip
    placed = power.n1_placed(grid, base, np.array([0.08, 0.08, 0.08, -0.01]), 1)
    assert placed[0] == pytest.approx(0.4) and placed[1] == 1.6 and placed[2] == pytest.approx(0.2) and placed[3] == 0.025


def test_the_gate_needs_power_and_both_severities_under_every_spread_model():
    power = _module("claim_a_acc_power")
    def results(theory, v1, v2, model_two=None):
        one = {"theory": {"share": theory}, "gain_x0.75": {"share": v1}, "gain_x1.25": {"share": v2}, "no_fold": {"share": 0.5}}
        return {"hold": one, "linear": model_two or one}
    assert power.gate(results(0.8, 0.2, 0.2))["passes"] is True
    assert power.gate(results(0.79, 0.2, 0.2))["passes"] is False
    assert power.gate(results(0.9, 0.21, 0.1))["passes"] is False
    weak = {"theory": {"share": 0.7}, "gain_x0.75": {"share": 0.1}, "gain_x1.25": {"share": 0.1}, "no_fold": {"share": 0.5}}
    assert power.gate(results(0.9, 0.1, 0.1, weak))["passes"] is False and power.gate(results(0.9, 0.1, 0.1))["by_model"]["linear"]["severity"]["gain_x0.75"] == pytest.approx(0.9)


def test_clopper_pearson_matches_the_closed_forms_at_the_ends_and_is_central_in_the_middle():
    power = _module("claim_a_acc_power")
    b = 0.025 ** (1 / 400)
    assert power.clopper_pearson(0, 400) == pytest.approx([0.0, 1 - b], abs=1e-6)
    assert power.clopper_pearson(400, 400) == pytest.approx([b, 1.0], abs=1e-6)
    lo, hi = power.clopper_pearson(200, 400)
    assert 0.449 < lo < 0.451 and 0.549 < hi < 0.551


def test_simulation_passes_a_true_theory_and_fails_it_when_a_gain_variant_is_true():
    power = _module("claim_a_acc_power")
    grid = np.array(E5)
    truth = lambda d, lam: 0.15 * 2 ** (d / 8 + lam)
    base_lines, _ = _lines(_report(_crossing_curve(lambda d, lam: 0.2)))
    base = power.base_crossings(base_lines, 1)
    world = power.design_lines(_table([(0.4, 0.2, 40)], truth), [(0.4, 0.2, 40)], grid, base, (0.1, 0.05, 40), 1)
    sd = np.full((20, len(E5)), 0.002)
    passed = power.simulate(world, world["curves"]["theory"], sd, 0.1, grid, 1, 200, 6, 200, 0)
    assert passed["passes"] == 6 and passed["empty_population"] == 0 and passed["population_size"]["max"] <= 20
    assert passed["passes_with_no_fold_in_rule"] <= passed["passes"]
    failed = power.simulate(world, world["curves"]["gain_x0.75"], sd, 0.1, grid, 1, 200, 6, 200, 0)
    assert failed["passes"] == 0
    assert power.distance_to_theory(grid, world["placed"])["no_fold"] == pytest.approx(math.log(1.03), abs=0.012)  # within the grid interpolation


# ---------------------------------------------------------------- the known-effect calibration


def test_calibration_reports_nominal_levels_and_a_planted_error_of_log_1_25():
    power, calibration = _module("claim_a_acc_power"), _module("claim_a_acc_calibration")
    grid = np.array(E5)
    truth = lambda d, lam: 0.15 * 2 ** (d / 8 + lam)
    base_lines, _ = _lines(_report(_crossing_curve(lambda d, lam: 0.2)))
    world = power.design_lines(_table([(0.4, 0.2, 40)], truth), [(0.4, 0.2, 40)], grid, power.base_crossings(base_lines, 1), (0.1, 0.05, 40), 1)
    assert calibration.PLANTED == pytest.approx(math.log(1.25))
    planted = calibration.planted_placements(grid, world["placed"]["theory"], 1.25)
    np.testing.assert_allclose(planted, np.clip(world["placed"]["theory"] * 1.25, 0.025, 1.6))
    out = calibration.calibrate(world, np.full((20, len(E5)), 0.002), 0.1, grid, 5, 200, 0)
    assert out["population_size"] == 20 and set(out["shares"]) == {"covers_E_P", "covers_D_one_sided", "rejects_P_vs_Q", "rejects_Q_vs_P", "rejects_T_vs_P"}
    assert out["shares"]["covers_E_P"]["nominal"] == 0.95 and out["shares"]["rejects_P_vs_Q"]["nominal"] == 0.025
    assert out["shares"]["rejects_T_vs_P"]["count"] == 5  # with almost no noise a quarter-octave error is detected every time
    assert abs(out["E_P_bias"]["mean"]) < 0.01


# ---------------------------------------------------------------- the committed-lattice draw


def test_setting_identifiers_are_read_from_reports_launch_records_and_nested_files_only(tmp_path):
    lattice = _module("claim_a_acc_lattice")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"args": {"kappa": None}, "instance": {"kappa": 0.8, "delta": 0.2, "horizon_quarters": 40}, "results": [{"value": 0.123}]}))
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"args": {"kappa": None, "delta": None, "horizon": 20}}))
    nested = tmp_path / "score.json"
    nested.write_text(json.dumps({"E": 0.5, "lines": [{"line": {"kappa": 0.4, "delta": 0.1, "horizon": 40, "delay": 0, "lam": 0.0}, "error": 0.9}],
                                  "settings": [{"kappa": 0.2, "delta": 0.2, "horizon": 40}]}))  # fmt: skip
    assert lattice.used_settings(report) == {(0.8, 0.2, 40)}
    assert lattice.used_settings(launch) == {(0.1, 0.05, 20)}
    assert lattice.used_settings(nested) == {(0.4, 0.1, 40), (0.2, 0.2, 40)}


def test_the_draw_excludes_used_settings_and_their_neighbours_and_permutes_the_rest_by_seed(tmp_path):
    lattice = _module("claim_a_acc_lattice")
    runs = tmp_path / "runs"
    (runs / "phase" / "launches").mkdir(parents=True)
    (runs / "claim_a" / "slug").mkdir(parents=True)
    (runs / "phase" / "a.json").write_text(json.dumps({"instance": {"kappa": 0.1, "delta": 0.05, "horizon_quarters": 40}, "results": []}))
    (runs / "phase" / "launches" / "b.json").write_text(json.dumps({"args": {"kappa": 0.55, "delta": 0.2, "horizon": 40}}))  # 1.375 from kappa 0.4, 1.45 from 0.8
    (runs / "claim_a" / "slug" / "c.json").write_text(json.dumps({"lines": [{"line": {"kappa": 0.8, "delta": 0.0125, "horizon": 40}}]}))
    spec = lattice.spec(7, runs)
    excluded = {(e["setting"]["kappa"], e["setting"]["delta"]) for e in spec["excluded"]}
    assert excluded == {(0.1, 0.05), (0.4, 0.2), (0.8, 0.0125)}
    neighbour = next(e for e in spec["excluded"] if e["setting"]["kappa"] == 0.4)
    assert neighbour["reasons"][0]["neighbour"] is True and neighbour["reasons"][0]["files"] == ["runs/phase/launches/b.json"]
    assert len(spec["unspent_ascending"]) == 22 and spec["unspent_ascending"] == sorted(spec["unspent_ascending"], key=lambda s: (s["kappa"], s["delta"]))
    assert sorted(map(json.dumps, spec["settings"])) == sorted(map(json.dumps, spec["unspent_ascending"]))
    assert spec["settings"] == lattice.spec(7, runs)["settings"] and spec["settings"] != lattice.spec(8, runs)["settings"]
    assert spec["sigmas"] == list(E5) and spec["draw_size"] == 4 and spec["base"] == {"kappa": 0.1, "delta": 0.05, "horizon": 40}
    assert all(s["horizon"] == 40 and s["kappa"] + s["delta"] <= 1 for s in spec["settings"])


def test_the_lattice_cli_writes_once_and_refuses_to_overwrite(tmp_path):
    runs = tmp_path / "runs"
    (runs / "phase").mkdir(parents=True)
    (runs / "claim_a").mkdir()
    out = tmp_path / "design"
    cmd = [sys.executable, str(EXPERIMENTS / "claim_a_acc_lattice.py"), "--seed", "3", "--runs", str(runs), "--out", str(out)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    spec = json.loads((out / "lattice_seed3.json").read_text())
    assert len(spec["settings"]) == 25 and spec["excluded"] == []
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0 and "exists" in again.stderr.lower()

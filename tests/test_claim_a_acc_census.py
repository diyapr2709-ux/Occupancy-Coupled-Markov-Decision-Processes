"""A-acc's second pass: the scorer's comparator-defined population and level, the nulls' grid cut, N3, and the census
gate's midpoint worlds, noise structure, rules and deciding command.

Every input is synthetic; no file under runs/ is read.
"""

import importlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
GRID = (0.0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8)
FULL = (*GRID, 1.131, 1.6)
PAIRS = ((0, 0.0), (2, 0.0))
CONTRAST = "planned_once_minus_greedy"
KEY = ("kappa", "delta", "horizon", "delay", "lam")


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


def _quadratic(gap: float, sigma_star: float):
    return lambda s: -gap + gap * (s / sigma_star) ** 2


def _report(curve, grid, kappa, delta, episodes=100, spread=0.0005, seed=7, tier="dev", shared=None, pairs=PAIRS) -> dict:
    """A phase report: planned-once minus greedy is curve(delay, sigma) plus episode noise; `shared` adds the same
    per-(line, sigma, episode) noise to every report built with it, as shared episodes would."""
    rng = np.random.default_rng(seed)
    results = []
    for delay, lam in pairs:
        for j, s in enumerate(grid):
            noise = rng.normal(0.0, spread, episodes) + (0.0 if shared is None else shared[(delay, lam)][j % shared[(delay, lam)].shape[0]])
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "greedy", "expected_failure_rate": [0.4] * episodes})
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "planned-once",
                            "expected_failure_rate": (0.4 + (curve(delay, s, lam) if curve.__code__.co_argcount == 3 else curve(delay, s)) + noise).tolist()})  # fmt: skip
    return {"args": {"tier": tier}, "instance": {"kappa": kappa, "delta": delta, "horizon_quarters": 40},
            "evaluation_episode_seeds": list(range(episodes)), "results": results}  # fmt: skip


def _predictions(rows: dict) -> dict:
    return {"contrast": CONTRAST, "sign_beyond_crossing": 1,
            "lines": [{**dict(zip(KEY, k)), "sigma_star": v[0], "sign_at_max_sigma": v[1]} for k, v in sorted(rows.items())]}  # fmt: skip


# ---------------------------------------------------------------- the scorer


def test_the_comparator_population_ignores_the_theorys_placements():
    score = _module("claim_a_acc_score")
    grid = np.array(GRID)
    a, b, c = (0.1, 0.05, 40, 0, 0.0), (0.1, 0.05, 40, 1, 0.0), (0.1, 0.05, 40, 2, 0.0)
    theory = {a: (None, -1), b: (0.2, 1), c: (0.3, 1)}  # a: the theory places it above; b: only the theory is inside
    comparator = {a: (0.3, 1), b: (None, -1), c: (0.4, 1)}
    assert score.population(grid, {"theory": theory, "x": comparator}, 1) == [c]
    assert score.population(grid, {"theory": theory, "x": comparator}, 1, "comparators") == [a, c]
    with pytest.raises(ValueError):
        score.population(grid, {"theory": theory}, 1, "union")


def test_the_level_moves_the_bound_and_the_lost_status():
    score = _module("claim_a_acc_score")
    d = np.linspace(-0.03, 0.97, 10001) - 0.005  # 0.0125 of the mass lies above 0 at about the 98.7th percentile
    at_025 = score.comparison(0.0, d, 0.025)
    at_0125 = score.comparison(0.0, d, 0.0125)
    assert at_025["alpha_one_sided"] == 0.025 and at_0125["alpha_one_sided"] == 0.0125
    assert at_0125["D_upper_one_sided"] > at_025["D_upper_one_sided"]


# ---------------------------------------------------------------- the nulls' cut


def test_the_nulls_take_the_base_crossing_on_the_cut_grid():
    nulls = _module("claim_a_acc_nulls")
    base = _report(lambda d, s: _quadratic(0.02, 1.0 if d == 0 else 0.1)(s), FULL, 0.1, 0.05, episodes=10, spread=0.0)
    settings = [{"kappa": 0.4, "delta": 0.2, "horizon": 40}]
    full = {(r["delay"]): r for r in nulls.n2_predictions(base, CONTRAST, 1, settings)["lines"]}
    cut = {(r["delay"]): r for r in nulls.n2_predictions(base, CONTRAST, 1, settings, 0.8)["lines"]}
    assert full[0]["sigma_star"] == pytest.approx(2.0, rel=0.05)  # crossing near 1.0, scaled by sqrt(0.6 / 0.15)
    assert cut[0]["sigma_star"] is None and cut[0]["sign_at_max_sigma"] == -1  # not crossed by 0.8: carried as above
    assert cut[2]["sigma_star"] == pytest.approx(full[2]["sigma_star"])


# ---------------------------------------------------------------- N3


def test_n3_recovers_a_log_linear_law_and_predicts_from_the_columns():
    n3 = _module("claim_a_acc_n3")
    pairs = ((0, 0.0), (2, 0.0), (0, 0.5), (4, 0.8))
    gap = {(0, 0.0): 0.02, (2, 0.0): 0.04, (0, 0.5): 0.01, (4, 0.8): 0.03}

    def law(k, d, delay, g):
        return 0.15 * (k / 0.1) ** 0.5 * (d / 0.05) ** -0.25 * math.exp(0.03 * delay) * (g / 0.02) ** 0.5

    def map_at(kappa, delta, seed):
        return _report(lambda d, s, lam: _quadratic(gap[(d, lam)], law(kappa, delta, d, gap[(d, lam)]))(s), GRID, kappa, delta, episodes=20, spread=0.0,
                       seed=seed, pairs=pairs)  # fmt: skip

    maps = [map_at(k, d, i) for i, (k, d) in enumerate(((0.1, 0.05), (0.4, 0.025), (0.2, 0.1), (0.1, 0.025), (0.4, 0.1)))]
    settings = [{"kappa": 0.05, "delta": 0.0125, "horizon": 40}]
    new_gap = {(0, 0.0): 0.02, (2, 0.0): -0.01, (0, 0.5): 0.01, (4, 0.8): 0.03}
    columns = [_report(lambda d, s, lam: -new_gap[(d, lam)], (0.0,), 0.05, 0.0125, episodes=20, spread=0.0, pairs=pairs)]
    with pytest.raises(ValueError, match="at least"):
        n3.n3_predictions(maps[:2], columns, settings, CONTRAST, 1, 0.8)
    out = n3.n3_predictions(maps, columns, settings, CONTRAST, 1, 0.8)
    assert out["training_points"] == 20
    assert out["coefficients"]["log_kappa"] == pytest.approx(0.5, abs=0.05)
    assert out["coefficients"]["log_delta"] == pytest.approx(-0.25, abs=0.05)
    assert out["coefficients"]["log_gap"] == pytest.approx(0.5, abs=0.1)  # the grid's linear interpolation of a quadratic biases it
    by_line = {(r["delay"], r["lam"]): r for r in out["lines"]}
    assert by_line[(2, 0.0)]["sigma_star"] is None and by_line[(2, 0.0)]["sign_at_max_sigma"] == 1  # a closed gap crosses below
    assert by_line[(0, 0.0)]["sigma_star"] == pytest.approx(law(0.05, 0.0125, 0, 0.02), rel=0.1)
    loo = out["leave_one_map_out"]
    assert len(loo) == 5 and all(entry["N3"] is not None and entry["N3"] < 0.2 for entry in loo)
    assert loo[0]["N1"] is None and loo[1]["N2"] is not None  # the base map has no base to rescale from; the others do
    with pytest.raises(ValueError, match="test setting"):
        n3.n3_predictions([*maps, map_at(0.05, 0.0125, 9)], columns, settings, CONTRAST, 1, 0.8)


# ---------------------------------------------------------------- the census gate


def _gate_inputs():
    """Base (0.1, 0.05) and settings A (0.4, 0.2), B (0.05, 0.0125); closure crossings far from N1, N2 and the gain variants."""
    power = _module("claim_a_acc_power")
    rows = []
    for (kappa, delta), gap, star in (((0.1, 0.05), 0.02, 0.1), ((0.4, 0.2), 0.08, 0.1), ((0.05, 0.0125), 0.08, 0.03)):
        theory = np.array([_quadratic(gap, star)(s) for s in FULL])
        curves = {"theory": theory, "gain_x0.75": power.variant_curve(theory, gap, 0.75), "gain_x1.25": power.variant_curve(theory, gap, 1.25)}
        for delay, lam in PAIRS:
            rows.append({"kappa": kappa, "delta": delta, "horizon": 40, "delay": delay, "lam": lam, "base": (kappa, delta) == (0.1, 0.05),
                         "G0": gap, "sigmas": list(FULL), "C": {k: v.tolist() for k, v in curves.items()}})  # fmt: skip
    cfg = {"base": {"kappa": 0.1, "delta": 0.05, "horizon": 40}, "settings": [{"kappa": 0.4, "delta": 0.2, "horizon": 40}, {"kappa": 0.05, "delta": 0.0125, "horizon": 40}],
           "delays": [0, 2], "lams": [0.0], "sigmas": list(GRID)}  # fmt: skip
    base = _report(lambda d, s: _quadratic(0.02, 0.1)(s), FULL, 0.1, 0.05, episodes=100, spread=0.0005)
    return rows, cfg, base


def _state(gate):
    rows, cfg, base = _gate_inputs()
    state = gate.prepare(rows, cfg, base)
    gate._init(state)
    return state


def test_midpoints_land_on_the_geometric_mean_and_record_their_route():
    gate = _module("claim_a_acc_census_gate")
    score = _module("score_phase_predictions")
    power = _module("claim_a_power")
    state = _state(gate)
    grid = state["grid"]
    noise_free = {**{v: state["placed"][v] for v in gate.VARIANTS[1:]}, **gate.null_placements(state["anchor"], state["gap0"])}
    for c in gate.RULE4:
        truth, routes = gate.world_truth(f"mid:{c}", noise_free)
        placed = np.array([power.placed_prediction(grid, score.crossing(grid, t, 1), 1) for t in truth])
        np.testing.assert_allclose(placed, np.sqrt(state["placed"]["theory"] * noise_free[c]), rtol=0.02)
        assert sum(routes.values()) == len(state["keys"])
    flat = np.full(len(grid), -0.01)  # no crossing on the grid at any gain: the quadratic route
    curve, route = gate.midpoint_curve(flat, -0.0, 0.3)
    assert route == "quadratic" and power.placed_prediction(grid, score.crossing(grid, curve, 1), 1) == pytest.approx(0.3, rel=1e-9)


def test_the_noise_shares_its_cross_setting_component_as_the_model_says():
    gate = _module("claim_a_acc_census_gate")
    state = _state(gate)
    pair_index, spread = state["pair_index"], np.ones(len(state["keys"]))
    rng = np.random.default_rng(1)
    emp = gate.draw_noise(rng, "empirical", 1.0, pair_index, spread, 50)
    np.testing.assert_array_equal(emp[0], emp[2])  # the same (delay, lam) at two settings draws the same residuals
    one = gate.draw_noise(rng, "gauss", 1.0, pair_index, spread, 50)
    np.testing.assert_allclose(one[0] / state["sd"][0][:, None], one[2] / state["sd"][0][:, None], equal_nan=True)
    assert gate.model_parameters("corner", 0.0)[1:] == (1.5, min(1.0, 2 * state["rho_c"]), min(1.0, 2 * state["rho_c"]))
    assert gate.model_parameters("gauss", -1.0)[3] == state["rho_c"]
    state["spread"] = np.array([2.0, 1.0, 1.0, 1.0])
    gate._init(state)
    np.testing.assert_array_equal(gate.line_spread("corner"), [2.0, 1.5, 1.5, 1.5])


def test_the_level_and_power_rules_read_their_bounds_as_stated():
    gate = _module("claim_a_acc_census_gate")

    def combo(world, passes, beaten, lost=0, datasets=2000):
        name = world.split(":")[1] if ":" in world else "N1"
        return {"world": world, "model": "gauss", "datasets": datasets, "pass": {"0.025": passes, "0.0125": passes},
                "beaten": {name: {"0.025": beaten[0], "0.0125": beaten[1]}}, "lost": {name: {"0.025": lost, "0.0125": lost}}}  # fmt: skip

    strong = combo("theory", 360, (0, 0), datasets=400)
    ok = gate.design_check([strong, combo("mid:N1", 0, (20, 8))], ("N1",), "upper")
    assert ok["level"] == "0.025" and ok["passes"] and ok["lost_licensed"]
    moved = gate.design_check([strong, combo("split:N1", 0, (50, 20))], ("N1",), "upper")
    assert moved["level"] == "0.0125" and moved["passes"]  # 50 of 2000 has an upper bound above 0.025, 20 of 2000 below
    none = gate.design_check([strong, combo("shift:N1", 0, (60, 55))], ("N1",), "upper")
    assert none["level"] is None and not none["passes"]
    weak = gate.design_check([combo("theory", 330, (0, 0), datasets=400), combo("mid:N1", 0, (20, 8))], ("N1",), "upper")
    assert weak["level"] == "0.025" and not weak["passes"]  # 330 of 400 = 0.825, exact lower bound below 0.80
    small = [strong, combo("mid:N1", 0, (10, 4), datasets=400)]
    assert gate.design_check(small, ("N1",), "point")["level"] == "0.025"  # 10 of 400 = 0.025 at its point
    assert gate.design_check(small, ("N1",), "upper")["level"] is None  # its upper bounds, 0.045 and 0.025+, both exceed 0.025
    unlicensed = gate.design_check([strong, combo("mid:N1", 0, (20, 8), lost=60)], ("N1",), "upper")
    assert unlicensed["passes"] and not unlicensed["lost_licensed"]
    with pytest.raises(ValueError):
        gate.design_check(small, ("N1",), "lenient")


def test_an_exact_closure_far_from_its_comparators_passes_and_a_midpoint_world_does_not_hand_it_the_comparison(monkeypatch):
    gate = _module("claim_a_acc_census_gate")
    _state(gate)
    theory = gate.run_combo(("theory", "gauss", 0.5, 200, 30, 300, (0, 1), None))
    assert theory["pass"]["0.025"] == 30
    for c in gate.RULE4:
        mid = gate.run_combo((f"mid:{c}", "gauss", 0.5, 200, 30, 300, (0, 2), None))
        assert mid["beaten"][c]["0.025"] <= 6, c  # D_c's true value is 0 here: the theory rarely beats c


def _plan(n: int, passes: bool) -> dict:
    """A planning file whose combinations give one design at n when `passes`."""
    combos = []
    for model, label in [(m, r) for m in ("gauss", "corner") for r in ("rho_c", 0.5, 1.0)] + [("empirical", 1.0), ("empirical_x1.5", 1.0)]:
        combos.append({"world": "theory", "model": model, "rho_x_label": label, "n": n, "datasets": 400, "pass": {"0.025": 400 if passes else 200, "0.0125": 400},
                       "beaten": {}, "lost": {}})  # fmt: skip
        for c in ("gain_x0.75", "gain_x1.25", "N1", "N2"):
            combos.append({"world": f"mid:{c}", "model": model, "rho_x_label": label, "n": n, "datasets": 400, "pass": {"0.025": 0, "0.0125": 0},
                           "beaten": {c: {"0.025": 4, "0.0125": 2}}, "lost": {c: {"0.025": 4, "0.0125": 2}}})  # fmt: skip
    return {"parameters": {"rho_c": 0.05}, "combos": combos}


def test_the_design_rule_takes_the_smallest_passing_n_at_the_next_grid_rho_x():
    gate = _module("claim_a_acc_census_gate")
    plan = _plan(400, True)
    assert gate.design_n(plan, 0.03) == (400, "rho_c")
    assert gate.design_n(plan, 0.7) == (400, 1.0)
    assert gate.design_n(_plan(400, False), 0.3) == (None, 0.5)
    assert gate.design_n(plan, 1.5) == (None, None)


def test_decide_runs_on_synthetic_dev_cells(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENTS))  # the pool's spawned worker imports the gate module by name
    gate = _module("claim_a_acc_census_gate")
    rows, cfg, _ = _gate_inputs()
    rng = np.random.default_rng(4)
    shared = {p: rng.normal(0.0, 0.0005, (len(FULL), 100)) for p in PAIRS}
    base = _report(lambda d, s: _quadratic(0.02, 0.1)(s), FULL, 0.1, 0.05, shared=shared)
    reports = {"table.json": rows, "settings.json": cfg, "phase_A.json": base, "phase_B.json": base, "plan.json": _plan(200, True),
               "phase_D1.json": _report(lambda d, s: _quadratic(0.03, 0.15)(s), GRID, 0.4, 0.025, seed=8, shared=shared),
               "phase_D2.json": _report(lambda d, s: _quadratic(0.03, 0.12)(s), GRID, 0.2, 0.1, seed=9, shared=shared),
               "phase_D3.json": _report(lambda d, s: _quadratic(0.03, 0.11)(s), GRID, 0.1, 0.025, seed=12, shared=shared),
               "phase_Dtest.json": _report(lambda d, s: _quadratic(0.03, 0.12)(s), GRID, 0.4, 0.2, seed=13, shared=shared),
               "phase_C1.json": _report(lambda d, s: -0.08, (0.0,), 0.4, 0.2, seed=10),
               "phase_C2.json": _report(lambda d, s: -0.08, (0.0,), 0.05, 0.0125, seed=11)}  # fmt: skip
    files = {}
    for name, obj in reports.items():
        files[name] = tmp_path / name
        files[name].write_text(json.dumps(obj))
    keys = [(0.4, 0.2, 40, d, lam) for d, lam in PAIRS] + [(0.05, 0.0125, 40, d, lam) for d, lam in PAIRS]
    for name, value in (("N1", 0.3), ("N2", 0.25), ("N0", 0.2)):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(_predictions({k: (value, 1) for k in keys})))
    for name, value in (("DECIDE_DATASETS", 20), ("DECIDE_NULL_DATASETS", 20), ("DECIDE_RESAMPLES", 300), ("OC_DATASETS", 5), ("OC_GAINS", (0.9,))):
        monkeypatch.setattr(gate, name, value)
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="PASS\n"))
    args = SimpleNamespace(table=files["table.json"], settings=files["settings.json"], base_map=files["phase_A.json"], rerun=files["phase_B.json"],
                           spent=[files["phase_D1.json"], files["phase_D2.json"], files["phase_D3.json"]], column=[files["phase_C1.json"], files["phase_C2.json"]],
                           comparator=[f"N1={files['N1']}", f"N2={files['N2']}"], plan=files["plan.json"], n=None, out=tmp_path / "out", workers=1)  # fmt: skip
    code = gate.cmd_decide(args, base, cfg, rows)
    written = json.loads(next((tmp_path / "out").glob("census_decide_*.json")).read_text())
    assert written["verdict"] in ("PASS", "FAIL") and code == (0 if written["verdict"] == "PASS" else 1)
    assert written["parameters"]["n"] == 200 and written["parameters"]["rho_x"] >= written["parameters"]["rho_c"]
    assert written["parameters"]["rule"] == ["gain_x0.75", "gain_x1.25", "N1", "N2"]
    assert written["inputs"]["plan_sha256"] and set(written["gap_compatibility"]) == {"0.4, 0.2", "0.05, 0.0125"}
    assert {c["world"].split(":")[0] for c in written["combos"]} == {"theory", "mid", "shift", "split", "gain"}
    with pytest.raises(ValueError, match="test setting"):
        gate.cmd_decide(SimpleNamespace(**{**vars(args), "spent": [files["phase_Dtest.json"], files["phase_D2.json"], files["phase_D3.json"]]}), base, cfg, rows)
    with pytest.raises(ValueError, match="exactly"):
        gate.cmd_decide(SimpleNamespace(**{**vars(args), "spent": [files["phase_D1.json"], files["phase_D2.json"]]}), base, cfg, rows)
    with pytest.raises(ValueError, match="comparator files"):
        gate.cmd_decide(SimpleNamespace(**{**vars(args), "comparator": [*args.comparator, f"N0={files['N0']}"]}), base, cfg, rows)
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="FAIL\n"))
    with pytest.raises(ValueError, match="does not reproduce"):
        gate.cmd_decide(args, base, cfg, rows)


def test_gain_worlds_rescale_the_closures_noise_gain_and_stay_out_of_the_size_rule():
    gate = _module("claim_a_acc_census_gate")
    power = _module("claim_a_power")
    score = _module("score_phase_predictions")
    state = _state(gate)
    truth, _ = gate.world_truth("gain:1.25", {})
    grid = state["grid"]
    placed = np.array([power.placed_prediction(grid, score.crossing(grid, t, 1), 1) for t in truth])
    np.testing.assert_allclose(placed, state["placed"]["gain_x1.25"])
    combo = gate.run_combo(("gain:1.25", "gauss", 0.5, 200, 20, 300, (0, 3), None))  # 0 of 20: exact upper bound 0.168
    assert combo["pass"]["0.025"] == 0  # the closure is beaten by the gain variant that is true
    check = gate.design_check([combo, {**combo, "world": "theory", "pass": {"0.025": 20, "0.0125": 20}}], gate.RULE4)
    assert check["sizes"]["0.025"] == {} and check["level"] is None
    summary = gate.oc_summary([combo])
    assert summary["curve"][0]["pass_share"]["0.025"] == 0.0 and summary["smallest_gain_failed_at_0.80"]["above_1"] == 1.25


def test_split_and_shift_nulls_land_where_they_should():
    gate = _module("claim_a_acc_census_gate")
    score = _module("score_phase_predictions")
    power = _module("claim_a_power")
    state = _state(gate)
    grid = state["grid"]
    other = {"N2": state["placed"]["gain_x1.25"] * 0 + 0.3}
    split, routes = gate.world_truth("split:N2", other)
    placed = np.array([power.placed_prediction(grid, score.crossing(grid, t, 1), 1) for t in split])
    np.testing.assert_allclose(placed[0::2], state["placed"]["theory"][0::2], rtol=1e-9)
    np.testing.assert_allclose(placed[1::2], 0.3, rtol=0.02)
    shift, routes = gate.world_truth("shift:N2", other)
    assert routes["family"] == 0
    placed = np.array([power.placed_prediction(grid, score.crossing(grid, t, 1), 1) for t in shift])
    np.testing.assert_allclose(placed, np.sqrt(state["placed"]["theory"] * 0.3), rtol=0.02)


def test_a_banned_or_non_dev_map_is_refused():
    gate = _module("claim_a_acc_census_gate")
    _, _, base = _gate_inputs()
    with pytest.raises(ValueError, match="phase_20261126"):
        gate.check_map(base, "phase_20261126_000000_1.json")
    with pytest.raises(ValueError, match="dev-tier"):
        gate.check_map({**base, "args": {"tier": "test"}}, "phase_x.json")
    out = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_a_acc_census_gate.py"), "decide", "t", "s", "m", "--out", "o"], capture_output=True, text=True)
    assert out.returncode != 0


def test_the_scorer_counts_and_sets_aside_lines_where_measurement_and_theory_share_a_bound():
    score = _module("claim_a_acc_score")
    grid = np.array(GRID)
    rng = np.random.default_rng(2)
    keys = [(0.1, 0.05, 40, d, 0.0) for d in range(6)]
    stars = [0.1, 0.15, 0.2, 0.3, 0.4, None]  # the last line never crosses on the grid: measured above
    lines = {k: (grid, np.array([[(-0.02 + 0.02 * s / st if st else -0.02)] * 50 for s in grid]) + rng.normal(0, 1e-4, (len(grid), 50)))
             for k, st in zip(keys, stars)}  # fmt: skip
    theory = {k: ((st, 1) if st else (None, -1)) for k, st in zip(keys, stars)}
    comparator = {k: (0.5, 1) for k in keys}
    out = score.score(lines, 50, grid, theory, {"x": comparator}, {}, 1, resamples=200, mode="comparators")
    assert out["population_size"] == 6 and out["shared_bound_lines"] == 1
    assert set(out["comparators_without_shared_bound"]) == {"x"}

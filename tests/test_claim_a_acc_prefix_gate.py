"""A-acc before the freeze: the stage-3 drivers on the half-octave grid, the planning gate on random prefixes, the cap
invariance of the paired statistic, and the beacon-seeded draw.

Every input is synthetic except the committed stage-3 scripts, which the drivers load by hash; no file under runs/ is read.
"""

import hashlib
import importlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DRIVERS = ROOT / "predictions" / "claim-a-acc-2026-12-07"
E5 = (0.0, 0.025, 0.035, 0.05, 0.071, 0.1, 0.141, 0.2, 0.283, 0.4, 0.566, 0.8, 1.131, 1.6)
TO_08 = E5[:12]
MAP_GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
PAIRS = ((0, 0.0), (2, 0.0))  # delays {0, 2} x lams {0.0}
CONTRAST = "planned_once_minus_greedy"


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


def _driver(name: str):
    spec = importlib.util.spec_from_file_location(name, DRIVERS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the stage-3 drivers


def test_the_drivers_grid_is_the_a_acc_grid_and_a_changed_closure_is_refused(tmp_path):
    compute = _driver("stage3e5_compute")
    assert tuple(compute.half_octave_grid()) == E5
    assert tuple(_module("claim_a_acc_grid").SIGMA_GRID) == E5
    changed = tmp_path / "stage3_compute.py"
    changed.write_bytes((compute.STAGE3 / "stage3_compute.py").read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="not the pinned"):
        compute.load_pinned(changed, compute.COMPUTE_SHA256)
    assert compute.load_pinned(compute.STAGE3 / "stage3_compute.py", compute.COMPUTE_SHA256).fold_ratio(0.0, 1.0) == 1.0


def test_the_predict_driver_uses_the_unfolded_closure_at_every_sigma_and_writes_both_grids(tmp_path):
    predict = _driver("stage3e5_predict")
    positive = [s for s in E5 if s > 0]

    def record(kappa, delta, nofold_offset):
        gain = {str(s): 0.05 * s for s in positive}  # F_greedy0 - F_greedy(s) = 0.05 s, so C = -G0 + 0.05 s crosses at 20 G0
        return {"kappa": kappa, "delta": delta, "horizon": 40, "delay": 0, "lam": 0.0, "G0": 0.01, "F_greedy0": 1.0,
                "F_greedy": {k: 1.0 - v for k, v in gain.items()}, "F_greedy_nofold": {k: 1.0 - v - nofold_offset for k, v in gain.items()}}  # fmt: skip

    results = tmp_path / "results.json"
    results.write_text(json.dumps([record(0.1, 0.05, 0.0), record(0.05, 0.0125, 0.002)]))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"base": {"kappa": 0.1, "delta": 0.05, "horizon": 40}, "settings": [{"kappa": 0.05, "delta": 0.0125, "horizon": 40}],
                                    "delays": [0], "lams": [0.0], "sigmas": list(E5)}))  # fmt: skip
    assert predict.main([str(results), str(settings), str(tmp_path / "out")]) == 0
    table = json.loads((tmp_path / "out" / "stage3e5_table.json").read_text())
    row = next(r for r in table if not r["base"])
    for i, s in enumerate(E5[1:], 1):  # the no-fold curve takes the unfolded value at every positive sigma, not only at 0.2, 0.4 and 0.8
        assert row["C"]["no_fold"][i] == pytest.approx(row["C"]["theory"][i] + 0.002)
    theory = json.loads((tmp_path / "out" / "grid_0.8" / "theory.json").read_text())
    assert [line["sigma_star"] for line in theory["lines"]] == [0.2]
    assert json.loads((tmp_path / "out" / "grid_0.8" / "settings.json").read_text())["sigmas"] == list(TO_08)
    assert json.loads((tmp_path / "out" / "grid_1.6" / "settings.json").read_text())["sigmas"] == list(E5)
    with pytest.raises(FileExistsError):
        predict.main([str(results), str(settings), str(tmp_path / "out")])


# ---------------------------------------------------------------- the cap at 0.8 cannot move D on the population


def test_the_paired_difference_is_the_same_with_the_grid_cut_at_0_8_or_run_to_1_6():
    power, score = _module("claim_a_power"), _module("claim_a_acc_score")
    rng = np.random.default_rng(3)
    grid16, grid08 = np.array(E5), np.array(TO_08)
    crossings = np.exp(rng.uniform(math.log(0.03), math.log(1.5), 400))  # some measured crossings above 0.8, none recrossing
    curves = np.array([[-0.02 + 0.02 * s / c for s in E5] for c in crossings])
    predicted = {name: np.exp(rng.uniform(math.log(0.03), math.log(0.75), 400)) for name in ("theory", "comparator")}
    diffs = []
    for grid in (grid16, grid08):
        measured = power.placements(grid, curves[:, : len(grid)], 1)
        diffs.append(score.errors(measured, predicted["theory"]) - score.errors(measured, predicted["comparator"]))
    assert (crossings > 0.8).sum() > 50
    np.testing.assert_allclose(diffs[0], diffs[1], atol=1e-12)


# ---------------------------------------------------------------- the planning gate


def _report(curve, grid, kappa, delta, episodes=40, spread=0.0005, seed=7, tier="dev") -> dict:
    rng = np.random.default_rng(seed)
    results = []
    for delay, lam in PAIRS:
        for s in grid:
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "greedy", "expected_failure_rate": [0.4] * episodes})
            results.append({"delay": delay, "lam": lam, "sigma": s, "policy": "planned-once",
                            "expected_failure_rate": (0.4 + curve(s) + rng.normal(0.0, spread, episodes)).tolist()})  # fmt: skip
    return {"args": {"tier": tier}, "instance": {"kappa": kappa, "delta": delta, "horizon_quarters": 40},
            "evaluation_episode_seeds": list(range(episodes)), "results": results}  # fmt: skip


def _quadratic(gap: float, sigma_star: float):
    """C(sigma) = -gap + gap (sigma / sigma_star)^2, crossing at sigma_star; its gain x s crosses at sigma_star / sqrt(s)."""
    return lambda s: -gap + gap * (s / sigma_star) ** 2


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Base (0.1, 0.05) crossing at 0.1 with gap 0.02; settings A (0.4, 0.2) and B (0.2, 0.1) whose closure crossings sit far
    from N1, N2 and both gain variants."""
    gate = _module("claim_a_acc_prefix_gate")
    power = _module("claim_a_acc_power")
    grid = np.array(TO_08)
    rows = []
    for (kappa, delta), gap, star in (((0.1, 0.05), 0.02, 0.1), ((0.4, 0.2), 0.08, 0.1), ((0.2, 0.1), 0.08, 0.07)):
        theory = np.array([_quadratic(gap, star)(s) for s in E5])
        curves = {"theory": theory, "gain_x0.75": power.variant_curve(theory, gap, 0.75), "gain_x1.25": power.variant_curve(theory, gap, 1.25),
                  "no_fold": np.array([_quadratic(gap, star * 1.3)(s) for s in E5])}  # fmt: skip
        for delay, lam in PAIRS:
            rows.append({"kappa": kappa, "delta": delta, "horizon": 40, "delay": delay, "lam": lam, "base": (kappa, delta) == (0.1, 0.05), "G0": gap,
                         "sigmas": list(E5), "C": {k: v.tolist() for k, v in curves.items()}})  # fmt: skip
    table, settings, base_map = tmp_path / "table.json", tmp_path / "settings.json", tmp_path / "phase_dev_base.json"
    table.write_text(json.dumps(rows))
    settings.write_text(json.dumps({"base": {"kappa": 0.1, "delta": 0.05, "horizon": 40}, "settings": [{"kappa": 0.4, "delta": 0.2, "horizon": 40},
                                    {"kappa": 0.2, "delta": 0.1, "horizon": 40}], "delays": [0, 2], "lams": [0.0], "sigmas": grid.tolist()}))  # fmt: skip
    base_map.write_text(json.dumps(_report(_quadratic(0.02, 0.1), MAP_GRID, 0.1, 0.05)))
    assert gate.BASE_SETTING == (0.1, 0.05)
    return table, settings, base_map


def _small(gate, table, settings, base_map, monkeypatch):
    for name, value in (("BATCH", 10), ("MAX_DATASETS", 20), ("RESAMPLES", 200)):
        monkeypatch.setattr(gate, name, value)
    gate._init(str(table), str(settings), str(base_map))


def test_the_settings_file_lines_must_match_the_base_map(tmp_path):
    gate = _module("claim_a_acc_prefix_gate")
    table, settings, base_map = _inputs(tmp_path)
    cfg = json.loads(settings.read_text())
    cfg["delays"] = [0, 2, 4]
    settings.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="lines are not"):
        gate._init(str(table), str(settings), str(base_map))


def test_a_map_of_the_banned_family_or_not_of_the_dev_tier_is_refused(tmp_path):
    gate = _module("claim_a_acc_prefix_gate")
    table, settings, base_map = _inputs(tmp_path)
    banned = tmp_path / "phase_20261126_000000_1.json"
    shutil.copy(base_map, banned)
    with pytest.raises(ValueError, match="phase_20261126"):
        gate.load_inputs(table, settings, banned)
    test_tier = tmp_path / "phase_test.json"
    test_tier.write_text(json.dumps(_report(_quadratic(0.02, 0.1), MAP_GRID, 0.1, 0.05, tier="test")))
    with pytest.raises(ValueError, match="dev-tier"):
        gate.load_inputs(table, settings, test_tier)


def test_nulls_follow_the_committed_rules():
    gate = _module("claim_a_acc_prefix_gate")
    base = {"sigma_star": 0.1, "sign": 1, "gap": 0.02}
    assert gate.null_prediction("N2", base, (0.4, 0.2, 40), 0.08) == (pytest.approx(0.2), 1)
    assert gate.null_prediction("N1", base, (0.4, 0.2, 40), 0.08) == (pytest.approx(0.2), 1)
    assert gate.null_prediction("N1", base, (0.4, 0.2, 40), -0.01) == (None, 1)
    assert gate.null_prediction("N1", {**base, "gap": -0.01}, (0.4, 0.2, 40), 0.08) == (0.1, 1)
    assert gate.null_prediction("N2", {**base, "sigma_star": None, "sign": -1}, (0.4, 0.2, 40), 0.08) == (None, -1)


def test_a_share_is_decided_by_its_exact_interval_or_else_at_its_point():
    gate = _module("claim_a_acc_prefix_gate")
    assert gate.decide(25, 25, 0.8, True) == (True, True)
    assert gate.decide(0, 25, 0.8, True) == (True, False)
    assert gate.decide(20, 25, 0.8, True) == (False, True)
    assert gate.decide(0, 25, 0.2, False) == (True, True)
    assert gate.decide(25, 25, 0.2, False) == (True, False)


def test_log_sigma_interpolation_keeps_sigma_zero_and_the_shared_points():
    gate = _module("claim_a_acc_prefix_gate")
    values = np.array([[5.0, 1.0, 2.0, 4.0]])
    out = gate.log_sigma_interp(np.array([0.0, 0.025, 0.035, 0.05, 0.1, 0.2]), np.array([0.0, 0.025, 0.05, 0.1]), values)
    assert out[0, 0] == 5.0 and out[0, 1] == 1.0 and out[0, 3] == 2.0 and out[0, 4] == 4.0 and out[0, 5] == 4.0
    assert out[0, 2] == pytest.approx(1.0 + math.log(0.035 / 0.025) / math.log(2.0))


def test_the_gate_passes_an_exact_closure_far_from_its_comparators_and_fails_it_when_a_gain_variant_is_true(tmp_path, monkeypatch):
    gate = _module("claim_a_acc_prefix_gate")
    table, settings, base_map = _inputs(tmp_path)
    _small(gate, table, settings, base_map, monkeypatch)
    prefix = gate._W["settings"]
    lines = gate._lines(prefix)
    for model in gate.MODELS:
        for anchoring in gate.ANCHORINGS:
            theory = gate.run_combo(lines, "theory", model, anchoring, 200, (0, 1, 0, 200, gate.MODELS.index(model)), [("R4", 0.8, True)])
            assert theory["meets"] and theory["share"]["R4"]["0.025"] == 1.0, (model, anchoring)
            severe = gate.run_combo(lines, "gain_x0.75", model, anchoring, 200, (0, 1, 0, 200, 0), [("R4", 0.2, False)])
            assert severe["meets"] and severe["share"]["R4"]["0.025"] == 0.0, (model, anchoring)
    no_fold = gate.run_combo(lines, "no_fold", "gauss", "measured", 200, (0, 1, 0, 200, 2), [("R5", 0.2, False)])
    assert no_fold["meets"] and no_fold["beaten_share"]["no_fold"] == 0.0
    result = gate.gate_prefix((0, prefix, 200, "R4"))
    assert result["passes"] and result["failed"] is None


def test_an_n_true_world_moves_the_theorys_crossing_to_the_nulls_placement(tmp_path, monkeypatch):
    gate = _module("claim_a_acc_prefix_gate")
    score = _module("score_phase_predictions")
    table, settings, base_map = _inputs(tmp_path)
    _small(gate, table, settings, base_map, monkeypatch)
    lines = gate._lines(gate._W["settings"])
    grid = gate._W["grid"]
    for world, null in (("N2_true", "N2"), ("N1_true", "N1")):
        curves = gate.true_curves(world, lines, "coherent")
        anchor = gate._W["anchors"]["coherent"]
        for (s, p), curve in zip(lines, curves):
            target = gate.null_prediction(null, anchor[p], s, gate._W["gap0"][(s, p)])[0]
            assert score.crossing(grid, curve, 1)[0] == pytest.approx(target, rel=0.05)


# ---------------------------------------------------------------- the draw


def test_the_draw_seed_is_tied_to_the_beacon_value_and_the_predictions(tmp_path):
    draw = _module("claim_a_acc_draw")
    digest = hashlib.sha256(b"pre-draw sums").hexdigest()
    seed = draw.draw_seed("ab" * 32, digest)
    assert seed == int(hashlib.sha256(bytes.fromhex("ab" * 32) + bytes.fromhex(digest)).hexdigest(), 16)
    assert seed != draw.draw_seed("ab" * 32, hashlib.sha256(b"other sums").hexdigest())
    with pytest.raises(ValueError):
        draw.draw_seed("ab", "00")
    unspent = [{"kappa": k, "delta": 0.0125, "horizon": 40} for k in (0.05, 0.1, 0.2, 0.4)]
    assert draw.permuted(unspent, seed) == draw.permuted(unspent, seed)
    assert sorted(map(json.dumps, draw.permuted(unspent, seed))) == sorted(map(json.dumps, unspent))
    lattice = tmp_path / "lattice.json"
    lattice.write_text(json.dumps({"unspent_ascending": unspent}))
    out = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_a_acc_draw.py"), str(lattice), "--randomness", "ab" * 32, "--sums-sha256", digest,
                          "--source", "test", "--out", str(tmp_path)], capture_output=True, text=True)  # fmt: skip
    assert out.returncode != 0 and "not the pinned" in out.stderr

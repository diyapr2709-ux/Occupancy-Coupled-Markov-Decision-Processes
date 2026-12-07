"""experiments/claim_s_fresh.py and experiments/cells/2026-12-05-claim-s-fresh-cells.json: the cell freshness rule against
runs/sampling/, the closed forms (the one-hot identity with the frozen second-order form, the exact lam = 0 closure against
Theorem 8.2, the two_drug root, the bound), the linear noise formula, draws keyed by instance, the scorer's rules on
synthetic reports, and the refusals of simulate."""

import copy
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
CELLS = EXPERIMENTS / "cells" / "2026-12-05-claim-s-fresh-cells.json"


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def cs():
    return _module("claim_s_fresh")


@pytest.fixture(scope="module")
def spec():
    return json.loads(CELLS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictions(cs):
    return cs.predict(CELLS, EXPERIMENTS / "claim_s_fresh.py")


def _arrays(C, p, kappa, delta):
    C, p = np.asarray(C, dtype=float), np.asarray(p, dtype=float)
    M = C.shape[1]
    return C, p, np.broadcast_to(np.asarray(kappa, dtype=float), (M,)).copy(), np.broadcast_to(np.asarray(delta, dtype=float), (M,)).copy()


def _seen_rates() -> tuple[set, set]:
    """Every kappa and delta of every cell in every outcome report under runs/sampling/ (the sampling_* reports and their
    score files; the claim_s_fresh_* files are predictions of the fresh cells, not seen outcomes)."""
    kappas, deltas = set(), set()
    for name in glob.glob(str(ROOT / "runs" / "sampling" / "sampling_*.json")) + glob.glob(str(ROOT / "runs" / "sampling" / "score_sampling_*.json")):
        try:
            report = json.loads(Path(name).read_text(encoding="utf-8"))
        except ValueError:
            continue
        cells = report.get("cells") if isinstance(report.get("cells"), list) else report.get("per_cell", [])
        for c in cells:
            if "kappa" in c and "delta" in c:
                kappas.add(float(c["kappa"]))
                deltas.add(float(c["delta"]))
    return kappas, deltas


# ---------------------------------------------------------------------------------------------------------------------
# The cell file


def test_every_cell_is_fresh_by_the_header_rule(cs, spec):
    seen_k, seen_d = _seen_rates()
    assert seen_k <= set(spec["seen_kappas"]) and seen_d <= set(spec["seen_deltas"]), "the pinned seen lists are stale"
    excluded = [np.asarray(m, dtype=float) for m in spec["excluded_matrices"].values()]
    for cell in spec["cells"]:
        C, p, kappa, delta = _arrays(cell["C"], cell["p"], cell["kappa"], cell["delta"])
        assert not set(kappa.tolist()) & set(spec["seen_kappas"]), cell["id"]
        assert not set(delta.tolist()) & set(spec["seen_deltas"]), cell["id"]
        assert cs.support_class(C, p) != "single-support", cell["id"]
        assert not any(m.shape == C.shape and np.array_equal(m, C) for m in excluded), cell["id"]
        if C.shape[0] == 2:
            assert not np.allclose(p, [0.5, 0.5]), cell["id"]


def test_cells_differ_from_every_seen_cell_as_full_tuples(spec):
    """Beyond the rate rule: no cell's (C, kappa, delta, lam, delay, p) equals a seen one-hot cell's."""
    seen = set()
    for name in glob.glob(str(ROOT / "runs" / "sampling" / "sampling_*.json")):
        report = json.loads(Path(name).read_text(encoding="utf-8"))
        for c in report["cells"]:
            seen.add((tuple(c["class_sizes"]), float(c["kappa"]), float(c["delta"]), float(c["lam"]), int(c["delay"])))
    assert seen, "no seen cells found under runs/sampling/"
    for cell in spec["cells"]:
        C = np.asarray(cell["C"], dtype=float)
        one_hot = (np.count_nonzero(C, axis=1) == 1).all() and set(np.unique(C)) <= {0.0, 1.0}
        assert not one_hot, cell["id"]


def test_the_cell_file_loads_predicts_and_holds_its_counts(cs, spec, predictions):
    assert predictions["family_counts"] == spec["family_counts"] == {"A": 8, "C": 25, "D": 6}
    assert len(predictions["cells"]) == 39 and predictions["instances"] == 12
    assert predictions["family_levels"] == {"A": 1 - 0.05 / 8, "C": 1 - 0.05 / 25, "D": 1 - 0.05 / 6}
    for pred in predictions["cells"]:
        assert pred["power_ratio"] > 0 and pred["window"] in (cs.WINDOW_SHORT, cs.WINDOW_LONG)
        if pred["family"] == "A":
            assert pred["support_class"] == "comonotone" and pred["rule"]["predicted_sign"] == -1
        if pred["family"] == "D":
            assert pred["window"] == cs.WINDOW_LONG
    assert not any(p["lam"] == 0.0 and p["support_class"] == "opposite-M2" for p in predictions["cells"]), "S-X2 gets no cell"


def test_bracket_cells_sit_at_half_and_twice_the_root(cs, predictions):
    by_instance = {}
    for pred in predictions["cells"]:
        if pred["lam_rule"] in ("low", "high"):
            by_instance.setdefault((pred["instance"], tuple(pred["kappa"]), pred["delay"]), {})[pred["lam_rule"]] = pred
    assert by_instance
    for pair in by_instance.values():
        for name, scale in (("low", 0.5), ("high", 2.0)):
            if name in pair:
                assert pair[name]["lam"] == pytest.approx(scale * pair[name]["lam_root"], abs=cs.LAM_ROOT_TOLERANCE)
                assert pair[name]["sign_G2"] == (1 if name == "low" else -1)


def test_predict_refuses_a_cell_off_its_lam_rule_or_window_rule(cs, spec, tmp_path):
    bad = copy.deepcopy(spec)
    low = next(c for c in bad["cells"] if c.get("lam_rule") == "low")
    low["lam"] = round(low["lam"] + 0.01, 5)
    path = tmp_path / "cells.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="lam_root"):
        cs.predict(path, EXPERIMENTS / "claim_s_fresh.py")
    bad = copy.deepcopy(spec)
    bad["cells"][0]["window"] = cs.WINDOW_LONG if bad["cells"][0]["window"] == cs.WINDOW_SHORT else cs.WINDOW_SHORT
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="window rule"):
        cs.predict(path, EXPERIMENTS / "claim_s_fresh.py")


def test_predictions_are_deterministic(cs, predictions):
    again = cs.predict(CELLS, EXPERIMENTS / "claim_s_fresh.py")
    assert cs.predictions_match(predictions["cells"], again["cells"])
    changed = copy.deepcopy(again["cells"])
    changed[3]["G2"] *= 1.001
    assert not cs.predictions_match(predictions["cells"], changed)


# ---------------------------------------------------------------------------------------------------------------------
# Closed forms


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.8])
def test_one_hot_second_order_equals_the_frozen_form(cs, lam):
    sm = _module("sampling_vs_mixing")
    sizes, q = (5, 3, 2), np.array([0.5, 0.3, 0.2])
    C = np.asarray(sm.cross_resistance(sizes))
    parts = cs.second_order_parts(C, sm.drug_mix(sizes, q), np.full(3, 0.1), np.full(3, 0.05), lam)
    assert parts["X"] == 0.0
    assert parts["G2"] == pytest.approx(sm.second_order_gap(q, 0.1, 0.05, lam), abs=1e-15)


def test_jensen_term_vanishes_without_memory(cs):
    C, p, kappa, delta = _arrays([[1, 0.4], [0.4, 1], [0.2, 0.9]], [0.5, 0.3, 0.2], [0.07, 0.11], [0.05, 0.03])
    assert cs.second_order_parts(C, p, kappa, delta, 0.0)["J"] == 0.0
    assert cs.second_order_parts(C, p, kappa, delta, 0.5)["J"] < 0.0


def test_exact_lam0_closure_matches_theorem_8_2_for_two_drug(cs):
    rho = 0.5
    C, p, kappa, delta = _arrays([[1, rho], [rho, 1]], [0.7, 0.3], [0.08, 0.05], [0.05, 0.03])
    cbar = C.T @ p
    r_star = kappa * cbar / (kappa * cbar + delta)
    a, b = 1 - delta - kappa * cbar, kappa * (1 - r_star)
    expected = rho * b[0] * b[1] * (1 - rho) ** 2 * p[0] * p[1] / (1 - a[0] * a[1] + kappa[0] * kappa[1] * (1 - rho) ** 2 * p[0] * p[1])
    assert cs.exact_gap_lam0(C, p, kappa, delta) == pytest.approx(expected, rel=1e-12)
    assert expected > 0.0  # S-X2: sampling raises long-run failure at lam = 0 under oppositely monotone columns


def test_exact_lam0_closure_matches_the_pair_formula_for_any_two_mechanism_matrix(cs):
    C, p, kappa, delta = _arrays([[1, 0.7], [0.5, 0.2], [0.2, 0.1]], [0.5, 0.3, 0.2], [0.12, 0.09], [0.04, 0.06])
    cbar, Sigma = cs.moments(C, p)
    r_star = kappa * cbar / (kappa * cbar + delta)
    a, b = 1 - delta - kappa * cbar, kappa * (1 - r_star)
    h12 = (p * C[:, 0] * C[:, 1]).sum()
    expected = -h12 * b[0] * b[1] * Sigma[0, 1] / (1 - a[0] * a[1] - kappa[0] * kappa[1] * Sigma[0, 1])
    assert cs.exact_gap_lam0(C, p, kappa, delta) == pytest.approx(expected, rel=1e-12)
    assert expected < 0.0  # comonotone columns: Sigma_12 > 0, so the exact gap is negative


def test_one_hot_c_gives_zero_exact_gap_at_lam0(cs):
    sm = _module("sampling_vs_mixing")
    for sizes, q in (((2, 2), np.array([0.5, 0.5])), ((5, 3, 2), np.array([0.6, 0.3, 0.1]))):
        C = np.asarray(sm.cross_resistance(sizes))
        assert cs.exact_gap_lam0(C, sm.drug_mix(sizes, q), np.full(len(sizes), 0.1), np.full(len(sizes), 0.05)) == 0.0


def test_lam_root_matches_the_two_drug_closed_form(cs):
    rho, kappa, delta = 0.5, 0.1, 0.05
    C, p, k, d = _arrays([[1, rho], [rho, 1]], [0.5, 0.5], kappa, delta)
    cbar = C.T @ p
    r_star = kappa * cbar[0] / (kappa * cbar[0] + delta)
    a = 1 - delta - kappa * cbar[0]
    lam_c = rho * (1 - r_star) / (1 + rho - 2 * rho * r_star + a * (1 - rho * r_star))
    root = cs.lam_root(C, p, k, d)
    assert root["lam_root"] == pytest.approx(lam_c, abs=1e-10) and root["sign_changes"] == 1
    assert cs.lam_root(*_arrays([[1, 0.7], [0.5, 0.2], [0.2, 0.1]], [0.5, 0.3, 0.2], 0.12, 0.04))["lam_root"] is None


def test_the_bound_lies_in_its_range_and_g2_is_nonpositive_above_it(cs):
    rng = np.random.default_rng(7)
    for _ in range(30):
        A, M = rng.integers(2, 5), rng.integers(2, 4)
        C = np.where(rng.random((A, M)) < 0.5, 1.0, rng.random((A, M)))
        C[np.arange(A), rng.integers(0, M, A)] = 1.0
        p = rng.dirichlet(np.ones(A))
        kappa, delta = rng.uniform(0.02, 0.4, M), rng.uniform(0.02, 0.5, M)
        if (np.diag(cs.moments(C, p)[1]) <= 1e-15).all():
            with pytest.raises(ValueError, match="void"):
                cs.lam_bound(C, p, kappa, delta)
            continue
        bound = cs.lam_bound(C, p, kappa, delta)
        assert 1 / 3 < bound <= 0.5
        for lam in (bound, 0.5 * (bound + 0.99), 0.99):
            assert cs.second_order_parts(C, p, kappa, delta, lam)["G2"] <= 1e-15


def test_support_class(cs):
    sm = _module("sampling_vs_mixing")
    uniform = lambda n: np.full(n, 1.0 / n)  # noqa: E731
    assert cs.support_class(np.asarray(sm.cross_resistance((2, 2))), uniform(4)) == "single-support"
    assert cs.support_class(np.array([[1, 0.7], [0.5, 0.2], [0.2, 0.1]]), uniform(3)) == "comonotone"
    assert cs.support_class(np.array([[1, 0.5, 0], [0, 0, 1], [0.4, 0.1, 0]]), uniform(3)) == "comonotone"  # per drug, not globally
    assert cs.support_class(np.array([[1, 0.35], [0.35, 1]]), np.array([0.6, 0.4])) == "opposite-M2"
    assert cs.support_class(np.array([[1, 0, 0], [0.4, 1, 0], [0.4, 0, 1]]), uniform(3)) == "general"
    assert cs.support_class(np.array([[1, 0.3, 0, 0], [0.3, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), uniform(4)) == "general"


def test_check_instance_refuses_the_premise_breakers(cs):
    C, p, kappa, delta = _arrays([[1, 0.5], [0.5, 1]], [0.6, 0.4], 0.1, 0.05)
    cs.check_instance(C, p, kappa, delta)
    with pytest.raises(ValueError):
        cs.check_instance(C, np.array([1.0, 0.0]), kappa, delta)
    with pytest.raises(ValueError):
        cs.check_instance(C, p, np.full(2, 0.6), np.full(2, 0.5))
    with pytest.raises(ValueError):
        cs.check_instance(np.array([[1, 0.5], [0, 0]]), p, kappa, delta)


# ---------------------------------------------------------------------------------------------------------------------
# Simulation pieces


def test_draws_are_shared_within_an_instance_and_independent_across(cs):
    p = np.array([0.6, 0.4])
    first = cs.draws(3, 0, 1000, p)
    assert np.array_equal(first, cs.draws(3, 0, 1000, p))
    assert not np.array_equal(first, cs.draws(3, 1, 1000, p))
    assert not np.array_equal(first, cs.draws(4, 0, 1000, p))
    assert abs(first.mean() - 0.4) < 0.1  # drug 1 is drawn with probability p_1


def test_monte_carlo_contains_the_exact_lam0_value(cs):
    """S-X2 on a non-cell instance: two_drug(0.5), skewed p, lam = 0, against Theorem 8.2's exact value."""
    C, p, kappa, delta = _arrays([[1, 0.5], [0.5, 1]], [0.7, 0.3], 0.08, 0.05)
    exact = cs.exact_gap_lam0(C, p, kappa, delta)
    pred = {"C": C.tolist(), "p": p.tolist(), "kappa": kappa.tolist(), "delta": delta.tolist(), "lam": 0.0, "delay": 1}
    drawn = np.stack([cs.draws(s, 0, 300 + 6000, p) for s in range(20)])
    out = cs.long_run(cs.model_for(pred), p, drawn, 300, 6000)
    gap, se = out["conditional"].mean(), out["conditional"].std(ddof=1) / np.sqrt(20)
    assert exact > 0.0
    assert abs(gap - exact) < 4 * se + 0.05 * exact


def test_linear_noise_matches_the_monte_carlo_spread(cs):
    C, p, kappa, delta = _arrays([[1, 0.5], [0.5, 1]], [0.7, 0.3], 0.07, 0.05)
    pred = {"C": C.tolist(), "p": p.tolist(), "kappa": kappa.tolist(), "delta": delta.tolist(), "lam": 0.2, "delay": 1}
    drawn = np.stack([cs.draws(s, 0, 500 + 4000, p) for s in range(20)])
    out = cs.long_run(cs.model_for(pred), p, drawn, 500, 4000)
    ratio = out["conditional"].std(ddof=1) / cs.linear_noise_sd(C, p, kappa, delta, 4000)
    assert 0.6 < ratio < 1.5


def test_simulate_cells_pairs_cells_of_one_instance_and_cuts_windows(cs, predictions):
    a = copy.deepcopy(next(c for c in predictions["cells"] if c["id"] == "C01"))
    b = copy.deepcopy(a) | {"id": "twin"}
    c = copy.deepcopy(a) | {"id": "longer", "window": 300}
    for pred in (a, b):
        pred["window"] = 200
    results = cs.simulate_cells([a, b, c], [0, 1, 2], burn_in=50)
    assert [len(r["gap_conditional_values"]) for r in results] == [3, 3, 3]
    assert results[0]["gap_conditional_values"] == results[1]["gap_conditional_values"]
    assert results[0]["gap_conditional_values"] != results[2]["gap_conditional_values"]


# ---------------------------------------------------------------------------------------------------------------------
# Scoring


def _report(predictions: dict, scale_by_id: dict | None = None, n: int = 100) -> dict:
    """Every cell's gaps at its reference (G2, or the exact value at lam = 0) times a per-cell scale, with 1% jitter."""
    rng = np.random.default_rng(0)
    cells = []
    for pred in predictions["cells"]:
        reference = pred["exact_lam0"] if pred["lam"] == 0.0 else pred["G2"]
        scale = (scale_by_id or {}).get(pred["id"], 1.0)
        values = scale * reference * (1.0 + 0.01 * rng.standard_normal(n))
        cells.append({"id": pred["id"], "gap_conditional_values": values.tolist()})
    return {"predictions_sha256": "x", "seeds": list(range(n)), "cells": cells}


def test_a_report_at_the_predictions_passes_every_verdict(cs, predictions):
    out = cs.score(_report(predictions), predictions)
    v = out["verdicts"]
    assert v["V1_comonotone_sign"] == "supported" and v["V3_second_order_sign"] == "pass"
    assert v["V4_mild_accuracy"] == "pass" and v["V4_exact_lam0_accuracy"] == "pass" and v["V5_bound_for_exact_gap"] == "consistent"
    assert all(b["status"] == "located" for b in v["root_brackets"]) and len(v["root_brackets"]) == 6
    assert not any(out["refutations"].values())
    assert out["resolved_sign_cells"] == out["sign_cells"] and out["predicted_positive_agreeing"] == out["predicted_positive_cells"]
    levels = {r["family"]: r["level"] for r in out["per_cell"]}
    assert levels == {"A": 1 - 0.05 / 8, "C": 1 - 0.05 / 25, "D": 1 - 0.05 / 6}


def test_a_positive_comonotone_cell_refutes_v1_and_fires_r1(cs, predictions):
    out = cs.score(_report(predictions, {"A02": -1.0}), predictions)
    assert out["verdicts"]["V1_comonotone_sign"] == "refuted" and out["refutations"]["R1_comonotone_sign_refuted"]


def test_an_unresolved_comonotone_cell_is_not_support(cs, predictions):
    out = cs.score(_report(predictions, {"A02": 0.0}), predictions)
    assert out["verdicts"]["V1_comonotone_sign"] == "unresolved"
    assert next(r for r in out["per_cell"] if r["id"] == "A02")["sign"] == "unresolved"


def test_a_wrong_second_order_sign_fails_v3_and_fires_r3(cs, predictions):
    out = cs.score(_report(predictions, {"C02": -1.0}), predictions)
    assert out["verdicts"]["V3_second_order_sign"] == "fail" and out["refutations"]["R3_second_order_sign_disagrees"]


def test_a_bracket_pair_with_one_sign_fires_r4(cs, predictions):
    out = cs.score(_report(predictions, {"C01": -1.0}), predictions)  # C01 predicted positive turns out negative, like C02
    assert any(b["status"] == "root-missed" for b in out["verdicts"]["root_brackets"]) and out["refutations"]["R4_root_missed"]


def test_too_few_resolved_sign_cells_is_inconclusive(cs, predictions):
    positive = {p["id"]: 0.0 for p in predictions["cells"] if p["family"] in ("C", "D") and p["rule"]["predicted_sign"] != 0}
    out = cs.score(_report(predictions, positive), predictions)
    assert out["verdicts"]["V3_second_order_sign"] == "inconclusive"
    assert out["refutations"]["R6_no_predicted_harm_observed"]


def test_no_observed_harm_fires_r6_alone(cs, predictions):
    positive = {p["id"]: 0.0 for p in predictions["cells"] if p["rule"]["predicted_sign"] > 0}
    assert len(positive) == 9  # seven low-bracket cells (the delay-2 cell included) and the two below-bound D cells
    out = cs.score(_report(predictions, positive), predictions)
    assert out["refutations"]["R6_no_predicted_harm_observed"] and not out["refutations"]["R3_second_order_sign_disagrees"]


def test_an_inaccurate_mild_cell_fails_v4_while_stress_cells_only_report(cs, predictions):
    out = cs.score(_report(predictions, {"C03": 1.6}), predictions)
    assert out["verdicts"]["V4_mild_accuracy"] == "fail"
    stress = cs.score(_report(predictions, {"C13": 1.6}), predictions)
    assert stress["verdicts"]["V4_mild_accuracy"] == "pass" and stress["verdicts"]["V3_second_order_sign"] == "pass"
    assert any(r["id"] == "C13" for r in stress["stress_cells"])
    assert next(r for r in stress["per_cell"] if r["id"] == "C13")["accuracy"] is None


def test_an_exact_cell_off_by_more_than_the_band_fails_the_exact_check(cs, predictions):
    out = cs.score(_report(predictions, {"A01": 1.3}), predictions)
    assert out["verdicts"]["V4_exact_lam0_accuracy"] == "fail"
    assert next(r for r in out["per_cell"] if r["id"] == "A01")["accuracy"] == "inaccurate"


def test_a_positive_gap_above_the_bound_refutes_v5_for_the_exact_gap(cs, predictions):
    out = cs.score(_report(predictions, {"D01": -1.0}), predictions)
    assert out["verdicts"]["V5_bound_for_exact_gap"] == "refuted-for-exact-gap" and out["refutations"]["R5_bound_fails_for_exact_gap"]
    untested = cs.score(_report(predictions, {"D01": 0.0}), predictions)
    assert untested["verdicts"]["V5_bound_for_exact_gap"] == "untested"


def test_score_refuses_a_report_of_other_cells(cs, predictions):
    report = _report(predictions)
    report["cells"] = report["cells"][:-1]
    with pytest.raises(ValueError, match="not the predictions' cells"):
        cs.score(report, predictions)


# ---------------------------------------------------------------------------------------------------------------------
# Refusals of simulate


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(EXPERIMENTS / "claim_s_fresh.py"), *args], cwd=ROOT, capture_output=True, text=True)


def test_simulate_refuses_other_tiers_and_tampered_predictions(cs, predictions, tmp_path):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(predictions), encoding="utf-8")
    out = _run("simulate", "--predictions", str(path), "--tier", "val", "--out", str(tmp_path / "out"))
    assert out.returncode == 2 and "dev seeds only" in out.stderr
    tampered = copy.deepcopy(predictions) | {"cells_sha256": "0" * 64}
    path.write_text(json.dumps(tampered), encoding="utf-8")
    out = _run("simulate", "--predictions", str(path), "--tier", "dev", "--out", str(tmp_path / "out"))
    assert out.returncode == 2 and "differs from the file the predictions were made from" in out.stderr
    tampered = copy.deepcopy(predictions)
    tampered["cells"][0]["G2"] *= 1.01
    path.write_text(json.dumps(tampered), encoding="utf-8")
    out = _run("simulate", "--predictions", str(path), "--tier", "dev", "--out", str(tmp_path / "out"))
    assert out.returncode == 2 and "different values" in out.stderr
    assert not (tmp_path / "out").exists()

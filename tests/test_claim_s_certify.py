"""experiments/claim_s_certify.py and experiments/cells/2026-12-07-claim-s-certify-cells.json: the recursion against
MeanFieldModel, the enumeration against brute force and exact rational arithmetic, the enclosure against the exact
lam = 0 closure, the a priori width, the freshness rule against runs/sampling/, predict's determinism and what it keeps
hidden, and the scorer's rules on synthetic reports. No test encloses or evaluates a gap on an instance of the cell
file: those are the outcomes certify reads."""

import glob
import itertools
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
CELLS = EXPERIMENTS / "cells" / "2026-12-07-claim-s-certify-cells.json"
FRESH_CELLS = EXPERIMENTS / "cells" / "2026-12-05-claim-s-fresh-cells.json"


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def cc():
    return _module("claim_s_certify")


@pytest.fixture(scope="module")
def spec():
    return json.loads(CELLS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictions(cc):
    return cc.predict(CELLS, EXPERIMENTS / "claim_s_certify.py")


def _instance(C, p, kappa, delta):
    C, p = np.asarray(C, dtype=float), np.asarray(p, dtype=float)
    M = C.shape[1]
    return C, p, np.full(M, float(kappa)), np.full(M, float(delta))


# Test instances: none is an instance of the cell file, and none is used to choose anything there.
ASYM = _instance([[1.0, 0.5], [0.2, 1.0]], [0.6, 0.4], 0.3, 0.6)
THREE = _instance([[1.0, 0.0, 0.0], [0.3, 1.0, 0.0], [0.0, 0.6, 1.0]], [0.3, 0.3, 0.4], 0.25, 0.7)


def test_depth_and_chunking(cc):
    assert cc.depth_for(2) == 24 and cc.depth_for(4) == 12 and cc.depth_for(3) == 15
    prefix, suffix, chunks = cc.chunking(2, 24)
    assert prefix + suffix == 24 and 2**suffix <= cc.LEAF_CHUNK and chunks == 2**prefix
    assert cc.chunking(2, 5) == (0, 5, 1)


def test_run_history_matches_the_mean_field_model_at_delay_0(cc):
    import torch

    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel, MeanFieldState

    C, p, kappa, delta = THREE
    lam = 0.4
    model = MeanFieldModel(ToyConfig(cross_resistance=tuple(map(tuple, C)), kappa=tuple(kappa), delta=tuple(delta), lam=lam, delay=0))
    rng = np.random.default_rng(np.random.SeedSequence(0, spawn_key=(7,)))
    for _ in range(5):
        draws = rng.integers(0, 3, 9)
        r0 = rng.uniform(0.0, 0.5, 3)
        state = MeanFieldState(torch.from_numpy(r0), torch.from_numpy(p.copy()), ())
        schedule = torch.nn.functional.one_hot(torch.from_numpy(draws), 3).to(torch.float64)
        _, rs, _ = model.simulate(schedule, state)
        _, r = cc.run_history(C, kappa, delta, lam, C.T @ p, r0, draws)
        np.testing.assert_allclose(r, rs[-1].numpy(), rtol=0, atol=1e-14)


def _brute_force(cc, C, p, kappa, delta, lam, n):
    c = cc.corners(C, p, kappa, delta)
    total = np.zeros(3)
    for draws in itertools.product(range(C.shape[0]), repeat=n):
        _, r = cc.run_history(C, kappa, delta, lam, c["pi0"], c["r0"], draws)
        total += np.prod(p[list(draws)]) * cc.mean_failure(r, C, p)
    return total - cc.mean_failure(c["r0"][2], C, p)


@pytest.mark.parametrize("instance,lam,n", [(ASYM, 0.3, 9), (THREE, 0.5, 6)])
def test_enumeration_equals_brute_force_and_orders_the_corners(cc, instance, lam, n):
    C, p, kappa, delta = instance
    out = cc.enclose(C, p, kappa, delta, lam, n)
    brute = _brute_force(cc, C, p, kappa, delta, lam, n)
    np.testing.assert_allclose([out["G_lo"], out["G_hi"], out["G_mid"]], brute, rtol=0, atol=1e-14)
    assert out["G_lo"] <= out["G_mid"] <= out["G_hi"]


def test_chunked_enumeration_equals_one_pass(cc, monkeypatch):
    C, p, kappa, delta = ASYM
    whole = cc.enclose(C, p, kappa, delta, 0.2, 12)
    monkeypatch.setattr(cc, "LEAF_CHUNK", 2**5)
    chunked = cc.enclose(C, p, kappa, delta, 0.2, 12)
    for key in ("G_lo", "G_hi", "G_mid"):
        assert abs(whole[key] - chunked[key]) < 1e-14


def test_enclosure_contains_the_exact_lam0_closure(cc):
    for (C, p, kappa, delta), n in ((ASYM, 18), (THREE, 9)):
        out = cc.enclose(C, p, kappa, delta, 0.0, n)
        exact = cc.exact_gap_lam0(C, p, kappa, delta)
        assert out["interval"][0] <= exact <= out["interval"][1]
        assert out["G_hi"] - out["G_lo"] <= cc.apriori_width(C, p, kappa, delta, 0.0, n) + 1e-15


def test_rational_closure_equals_the_float_closure_and_theorem_8_2(cc):
    rng = np.random.default_rng(np.random.SeedSequence(1, spawn_key=(7,)))
    for _ in range(6):
        A, M = int(rng.integers(2, 5)), int(rng.integers(2, 4))
        C = np.round(rng.random((A, M)), 2)
        C[np.arange(A), rng.integers(0, M, A)] = 1.0
        p = np.round(0.9 * rng.dirichlet(np.ones(A)) + 0.1 / A, 2)  # two decimals, each at least 0.02
        p[-1] = float(1 - sum(Fraction(repr(float(x))) for x in p[:-1]))  # so the decimals sum to exactly 1
        kappa, delta = np.round(rng.uniform(0.05, 0.4, M), 2), np.round(rng.uniform(0.05, 0.5, M), 2)
        exact = cc.exact_gap_lam0_rational(C, p, kappa, delta)
        assert abs(float(exact) - cc.exact_gap_lam0(C, p, kappa, delta)) < 1e-12
    rho, p1, k, d = Fraction(2, 5), Fraction(3, 10), Fraction(1, 5), Fraction(3, 10)
    p2 = 1 - p1
    cbar = [p1 + rho * p2, rho * p1 + p2]
    r_star = [k * x / (k * x + d) for x in cbar]
    a = [1 - d - k * x for x in cbar]
    b = [k * (1 - r) for r in r_star]
    sig = -((1 - rho) ** 2) * p1 * p2  # Sigma_12 for two_drug(rho)
    h12 = p1 * rho + p2 * rho  # sum_a p_a C_a1 C_a2
    theorem = -h12 * b[0] * b[1] * sig / (1 - a[0] * a[1] - k * k * sig)  # Theorem 8.2 (ii)
    got = cc.exact_gap_lam0_rational([[1.0, 0.4], [0.4, 1.0]], [0.3, 0.7], 0.2, 0.3)
    assert got == theorem and got > 0
    with pytest.raises(ValueError, match="sum to exactly 1"):
        cc.exact_gap_lam0_rational([[1.0, 0.4], [0.4, 1.0]], [0.3, 0.7000001], 0.2, 0.3)


def test_float_enumeration_matches_exact_rational_arithmetic(cc):
    C, p, kappa, delta = ASYM
    lam, n = 0.35, 6
    q = lambda x: Fraction(repr(float(x)))  # noqa: E731
    Cq = [[q(x) for x in row] for row in C]
    pq, kq, dq, lq = [q(x) for x in p], q(kappa[0]), q(delta[0]), q(lam)
    cbar = [sum(pq[a] * Cq[a][j] for a in range(2)) for j in range(2)]
    r_star = [kq * x / (kq * x + dq) for x in cbar]

    def failure(r):
        return sum(pq[a] * (1 - (1 - Cq[a][0] * r[0]) * (1 - Cq[a][1] * r[1])) for a in range(2))

    lo = [min(Cq[a][j] for a in range(2)) for j in range(2)]
    hi = [max(Cq[a][j] for a in range(2)) for j in range(2)]
    starts = [(lo, [kq * x / (kq * x + dq) for x in lo]), (hi, [kq * x / (kq * x + dq) for x in hi]), (cbar, r_star)]
    totals = [Fraction(0)] * 3
    for draws in itertools.product(range(2), repeat=n):
        w = Fraction(1)
        for a in draws:
            w *= pq[a]
        for k, (pi0, r0) in enumerate(starts):
            pi, r = list(pi0), list(r0)
            for a in draws:
                pi = [lq * pi[j] + (1 - lq) * Cq[a][j] for j in range(2)]
                r = [r[j] + kq * pi[j] * (1 - r[j]) - dq * r[j] for j in range(2)]
            totals[k] += w * failure(r)
    exact = [t - failure(r_star) for t in totals]
    out = cc.enclose(C, p, kappa, delta, lam, n)
    for key, value in zip(("G_lo", "G_hi", "G_mid"), exact):
        assert abs(out[key] - float(value)) <= out["float_bound"]
    assert out["interval"][0] <= float(exact[0]) and float(exact[1]) <= out["interval"][1]


def test_apriori_width_bounds_the_enclosure_and_shrinks_with_depth(cc):
    for C, p, kappa, delta in (ASYM, THREE):
        widths = []
        for n in (4, 6, 8):
            if C.shape[0] ** n > 2**16:
                continue
            for lam in (0.0, 0.3, 0.7):
                out = cc.enclose(C, p, kappa, delta, lam, n)
                assert out["G_hi"] - out["G_lo"] <= cc.apriori_width(C, p, kappa, delta, lam, n) + 1e-15
            widths.append(cc.apriori_width(C, p, kappa, delta, 0.3, n))
        assert all(x > y for x, y in zip(widths, widths[1:]))


def _seen_from_files() -> dict:
    kappas, deltas = set(), set()
    for name in glob.glob(str(ROOT / "runs" / "sampling" / "sampling_*.json")) + glob.glob(str(ROOT / "runs" / "sampling" / "score_sampling_*.json")):
        try:
            report = json.loads(Path(name).read_text(encoding="utf-8"))
        except ValueError:
            continue
        cells = report.get("cells") if isinstance(report.get("cells"), list) else report.get("per_cell", [])
        for c in cells:
            for key, bucket in (("kappa", kappas), ("delta", deltas)):
                if c.get(key) is not None:
                    bucket.update(np.atleast_1d(c[key]).tolist())
    for name in glob.glob(str(ROOT / "runs" / "sampling" / "claim_s_fresh_predictions_*.json")):
        for c in json.loads(Path(name).read_text(encoding="utf-8"))["cells"]:
            kappas.update(c["kappa"])
            deltas.update(c["delta"])
    fresh = json.loads(FRESH_CELLS.read_text(encoding="utf-8"))
    kappas.update(fresh["seen_kappas"])
    deltas.update(fresh["seen_deltas"])
    matrices = [c["C"] for c in fresh["cells"]] + list(fresh["excluded_matrices"].values())
    rhos = {m[0][1] for m in matrices if len(m) == 2 and len(m[0]) == 2 and m[0][1] == m[1][0] and m[0][0] == m[1][1] == 1.0}
    broad = {m[-1][0] for m in matrices if len(m) == 4 and len(m[0]) == 3 and len(set(m[-1])) == 1}
    return {"kappa": kappas, "delta": deltas, "rho": rhos - {0.0}, "broad": broad}


def test_the_seen_lists_cover_every_seen_value_and_every_instance_is_fresh(cc, spec):
    seen = _seen_from_files()
    assert seen["kappa"] <= set(spec["seen_kappas"])
    assert seen["delta"] <= set(spec["seen_deltas"])
    assert seen["rho"] <= set(spec["seen_two_drug_rhos"])
    assert seen["broad"] <= set(spec["seen_broad_drug_entries"])
    assert all(k + d <= 1 for k in {i["kappa"] for i in spec["instances"]} for d in spec["delta_ladder"])
    for inst in spec["instances"]:
        cc.check_freshness(inst, spec)
        C = np.asarray(inst["C"])
        p = np.asarray(inst["p"])
        assert sum(Fraction(repr(x)) for x in inst["p"]) == 1
        assert not (len(p) == 2 and np.allclose(p, 0.5)), "p = (1/2, 1/2) is the mix of every scratch two-drug check"
        if inst["family"] == "two_drug":
            assert np.allclose(C, [[1.0, inst["rho"]], [inst["rho"], 1.0]])
        else:
            assert (np.count_nonzero(C, axis=1) == C.shape[1]).any(), "the broad drug must carry every mechanism"


def test_check_freshness_refuses_a_seen_value(cc, spec):
    inst = dict(spec["instances"][0])
    with pytest.raises(ValueError, match="rate"):
        cc.check_freshness(inst | {"kappa": 0.41}, spec)
    with pytest.raises(ValueError, match="rate"):
        cc.check_freshness(inst, spec | {"delta_ladder": [0.11, 0.5]})
    with pytest.raises(ValueError, match="rho"):
        cc.check_freshness(inst | {"rho": 0.62}, spec)


def test_predict_is_deterministic_fixes_the_points_and_hides_h3(cc, predictions):
    again = cc.predict(CELLS, EXPERIMENTS / "claim_s_certify.py")
    json.dumps(predictions)  # the file predict writes must serialise without numpy scalars
    assert cc.predictions_match(cc.flat_points(again["instances"]), cc.flat_points(predictions["instances"]))
    ladder = json.loads(CELLS.read_text(encoding="utf-8"))["delta_ladder"]
    for inst in predictions["instances"]:
        roles = [pt["role"] for pt in inst["points"]]
        assert inst["delta"][0] in ladder and [t["delta"] for t in inst["ladder_trace"]] == sorted(ladder)
        powered = [t["delta"] for t in inst["ladder_trace"] if t["powered"]]
        assert inst["delta"][0] == (min(powered) if powered else max(ladder))
        if inst["family"] == "two_drug":
            assert roles == ["consistency", "low", "root", "high"] and inst["n"] == 24
            assert 2.0 * inst["lam_root"] < 0.99
            lams = {pt["role"]: pt["lam"] for pt in inst["points"]}
            assert lams["low"] == pytest.approx(0.5 * inst["lam_root"]) and lams["high"] == pytest.approx(2.0 * inst["lam_root"])
            assert lams["consistency"] == 0.0 and "exact_lam0" in inst["points"][0]
        else:
            assert roles[0] == "h3" and inst["n"] == 12
            assert all("exact_lam0" not in pt for pt in inst["points"]), "predict must not compute what H3 scores"


def _report(predictions, override=None, extra=()):
    """Synthetic certification rows: every signed point at its predicted sign, the lam = 0 rows around the closure."""
    override = override or {}
    points = []
    for inst in predictions["instances"]:
        for pt in inst["points"]:
            key = (inst["id"], pt["role"])
            if pt["role"] == "h3":
                row = {"exact_lam0": "1/1000", "exact_lam0_float": 0.001, "positive": True}
            elif pt["role"] == "consistency":
                row = {"interval": [pt["exact_lam0"] - 1e-9, pt["exact_lam0"] + 1e-9]}
            else:
                centre = 1e-4 * pt["predicted_sign"]
                row = {"interval": [centre - 1e-6, centre + 1e-6]}
            points.append({"id": inst["id"], "role": pt["role"], "lam": pt["lam"]} | row | override.get(key, {}))
    return {"points": points + list(extra)}


def _powered(predictions):
    return [i["id"] for i in predictions["instances"] if i["family"] == "two_drug" and i["bracket"]
            and all(pt["powered"] for pt in i["points"] if pt["role"] in ("low", "high"))]  # fmt: skip


def test_score_on_synthetic_reports(cc, predictions):
    two_drug = [i["id"] for i in predictions["instances"] if i["family"] == "two_drug"]
    powered = _powered(predictions)
    out = cc.score(_report(predictions), predictions)
    assert out["consistency"] == "pass" and out["H3"]["status"] == "pass"
    assert all(r["status"] == "below" for r in out["H2_instances"]) and out["H2"] == "pass"
    assert out["H1"] == ("pass" if len(powered) >= cc.H1_MIN_PASS else "inconclusive")
    for target in powered[:1]:
        wrong = cc.score(_report(predictions, {(target, "low"): {"interval": [-2e-4, -1e-4]}}), predictions)
        assert wrong["H1"] == "fail"
        unresolved = cc.score(_report(predictions, {(target, "high"): {"interval": [-1e-4, 1e-4]}}), predictions)
        assert unresolved["H1"] == "fail", "a powered point left unresolved counts against the prediction"
    target = two_drug[0]
    above = cc.score(_report(predictions, {(target, "root"): {"interval": [1e-6, 2e-6]}}), predictions)
    assert next(r for r in above["H2_instances"] if r["id"] == target)["status"] == "above" and above["H2"] == "fail"
    few = cc.score(_report(predictions, {(i, "root"): {"interval": [-1e-6, 1e-6]} for i in two_drug}), predictions)
    assert few["H2"] == "inconclusive"
    h3 = next(i["id"] for i in predictions["instances"] if i["family"] == "broad_drug")
    negative = cc.score(_report(predictions, {(h3, "h3"): {"exact_lam0": "-1/1000", "exact_lam0_float": -0.001, "positive": False}}), predictions)
    assert negative["H3"]["status"] == "fail"


def test_a_consistency_miss_stops_scoring(cc, predictions):
    target = next(i["id"] for i in predictions["instances"] if i["family"] == "two_drug")
    missed = cc.score(_report(predictions, {(target, "consistency"): {"interval": [1.0, 2.0]}}), predictions)
    assert missed["consistency"].startswith("CODE ERROR") and "H1" not in missed and "H3" not in missed


def test_score_reads_the_bisection_bracket(cc, predictions):
    powered = _powered(predictions)
    if not powered:
        pytest.skip("no powered two-drug instance in the predictions")
    inst = next(i for i in predictions["instances"] if i["id"] == powered[0])
    lam = {pt["role"]: pt["lam"] for pt in inst["points"]}
    extra = [{"id": inst["id"], "role": "bisect", "lam": 0.75 * lam["root"], "interval": [1e-6, 2e-6]},
             {"id": inst["id"], "role": "bisect", "lam": 0.875 * lam["root"], "interval": [-2e-6, -1e-6]}]  # fmt: skip
    out = cc.score(_report(predictions, extra=extra), predictions)
    zero = next(z for z in out["zeros"] if z["id"] == inst["id"])
    assert zero["bracket"] == [0.75 * lam["root"], 0.875 * lam["root"]]
    assert zero["ratio_to_lam_root"] == pytest.approx([0.75, 0.875])


def test_score_refuses_a_report_of_other_points(cc, predictions):
    report = _report(predictions)
    report["points"] = report["points"][1:]
    with pytest.raises(ValueError, match="points"):
        cc.score(report, predictions)


def test_certified_bisection_keeps_opposite_signs_at_its_ends(cc):
    C, p, kappa, delta = ASYM
    root = cc.lam_root(C, p, kappa, delta)["lam_root"]
    pred = {"id": "X", "family": "two_drug", "C": C.tolist(), "p": p.tolist(), "kappa": kappa.tolist(), "delta": delta.tolist(), "n": 14,
            "lam_root": root, "points": [{"role": role, "lam": scale * root, "n": 14} for role, scale in (("low", 0.5), ("root", 1.0), ("high", 2.0))]}  # fmt: skip
    rows = cc.certify_instance(pred, tolerance=0.05, max_steps=6)
    signed = sorted((r["lam"], cc.sign_of_interval(r["interval"])) for r in rows)
    assert [s for _, s in signed][0] == 1 and [s for _, s in signed][-1] == -1
    positive = [lam for lam, s in signed if s > 0]
    negative = [lam for lam, s in signed if s < 0]
    a = max(lam for lam in positive if lam < min(negative))
    b = min(lam for lam in negative if lam > a)
    assert a < b and (b - a <= 0.05 * root or any(r["role"] == "bisect" and cc.sign_of_interval(r["interval"]) == 0 for r in rows) or sum(r["role"] == "bisect" for r in rows) == 6)


def test_certify_refuses_tampered_predictions(cc, predictions, tmp_path):
    tampered = dict(predictions) | {"cells_sha256": "0" * 64}
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    run = subprocess.run([sys.executable, str(EXPERIMENTS / "claim_s_certify.py"), "certify", "--predictions", str(path), "--out", str(tmp_path)],
                         cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 2 and "cell file differs" in run.stderr

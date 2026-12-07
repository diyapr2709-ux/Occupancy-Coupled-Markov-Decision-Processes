"""The second robust predictor version (experiments/predict_robust_gap_v2.py): headroom pre-gate and annealed search."""

import glob
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 12
V1_CITABLE_SCRIPT_SHA = "43a31e49027575a324829c62544fba6f317ca7d7653373744978d133682d272d"  # decisions/2026-12-05-predictor.md, rerun entry


def _modules():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import predict_robust_gap
        import predict_robust_gap_v2
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return predict_robust_gap, predict_robust_gap_v2


@pytest.fixture(scope="module")
def mods():
    return _modules()


@pytest.fixture(scope="module")
def cells(mods):
    return mods[1].load_cells(ROOT / mods[1].DEFAULT_CELLS)[0]


def test_v2_cells_keep_the_v1_family_and_add_only_the_scan_alphas_and_the_pre_gate(mods, cells):
    v1_cells = mods[0].load_cells(ROOT / mods[0].DEFAULT_CELLS)[0]
    for block in ("nominal", "families", "structures", "alphas", "margin_m", "entropy_spaces"):
        assert cells[block] == v1_cells[block]
    assert cells["mean_field_only_alphas"] == [0.15, 0.2, 0.25]
    assert cells["gates"]["headroom_threshold"] == 2 * cells["margin_m"]
    assert "whichever" in cells["gates"]["P1"] and "deterministic" in cells["gates"]["P1"]
    assert cells["optimiser"]["robust_search"]["starts"] == 64 and cells["optimiser"]["robust_search"]["steps"] == 2000


def test_v2_cells_refuse_scan_alphas_inside_the_protocol_grid(mods, cells, tmp_path):
    broken = dict(cells, mean_field_only_alphas=[0.1])
    path = tmp_path / "cells.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the protocol grid"):
        mods[1].load_cells(path)


def test_smoothed_worst_bounds_the_max_from_above_and_tends_to_it(mods):
    per_scenario = torch.tensor([[0.10, 0.30], [0.12, 0.25], [0.09, 0.31]], dtype=torch.float64)
    exact = mods[1].smoothed_worst(per_scenario, None)
    assert torch.equal(exact, per_scenario.amax(0))
    for tau in (0.05, 0.001, 1e-5):
        smoothed = mods[1].smoothed_worst(per_scenario, tau)
        assert (smoothed >= exact).all() and (smoothed - exact <= tau * torch.log(torch.tensor(3.0))).all()
    taus = mods[1].tau_schedule({"steps": 8, "tau_start": 0.05, "tau_end": 0.0001, "anneal_fraction": 0.75})
    assert len(taus) == 8 and taus[0] == 0.05 and taus[5] == pytest.approx(0.0001) and taus[6:] == [None, None]


def _table(class_rows, drug_rows):
    return {"class": {a: {"worst": w, "mean": m} for a, (w, m) in class_rows.items()}, "drug": {a: {"worst": w, "mean": m} for a, (w, m) in drug_rows.items()}}


def test_pre_gate_classifies_before_the_p_gates(mods, cells):
    grid = {"0": (0.30, 0.30), "0.1": (0.25, 0.25), "0.15": (0.24, 0.24), "1": (0.27, 0.27)}
    drug = {"0": (0.30, 0.30), "0.1": (0.29, 0.29), "0.15": (0.29, 0.29), "1": (0.28, 0.28)}
    passes = mods[1].gates(_table(grid, drug), {"worst": 0.24, "mean_class_entropy": 0.3}, {"worst": 0.27}, cells)
    assert list(passes)[:4] == ["headroom", "headroom_threshold", "headroom_passes", "classification"]
    assert passes["headroom"] == pytest.approx(0.06) and passes["classification"] == "gate passes"
    assert passes["worst"]["argmin_alpha"]["class"] == "0.1"  # the protocol grid, not the scan alpha 0.15
    assert passes["extended_grid"]["worst"]["argmin_alpha"]["class"] == "0.15"
    no_headroom = mods[1].gates(_table(grid, drug), {"worst": 0.29, "mean_class_entropy": 0.3}, {"worst": 0.295}, cells)
    assert no_headroom["headroom"] == pytest.approx(0.01) and no_headroom["classification"] == "no headroom"
    flat = {"0": (0.30, 0.30), "0.1": (0.299, 0.299), "1": (0.30, 0.30)}
    no_value = mods[1].gates(_table(flat, flat), {"worst": 0.24, "mean_class_entropy": 0.3}, {"worst": 0.27}, cells)
    assert no_value["headroom_passes"] and no_value["classification"] == "no entropy value" and no_value["worst"]["P2"] is False


def test_annealed_search_is_no_worse_than_any_schedule_it_is_seeded_with(mods, cells):
    nominal = mods[0].build_nominal((2, 1), cells, horizon=HORIZON)
    kernel = mods[0].mechanism_family(nominal, cells)
    seed = torch.eye(3, dtype=torch.float64)[torch.tensor([0, 2] * (HORIZON // 2))]
    spec = dict(cells["optimiser"]["robust_search"], starts=6, steps=12)
    out = mods[1].robust_mixed_schedule(nominal, kernel, spec, [seed])
    assert out["worst"] <= float(mods[0].scenario_failures(nominal, kernel, seed).max()) + 1e-12
    assert out["starts"] == 6 and out["informed_starts"] == 4


def test_seed_schedules_read_the_first_versions_outputs_for_the_structure(mods):
    paths = [Path(p) for p in glob.glob(str(ROOT / mods[1].SEED_FILES))]
    if not paths:
        pytest.skip("no 2026-12-05 predictor outputs on this machine")
    seeds, sources = mods[1].seed_schedules((8, 5, 4, 2, 1), paths)
    assert sources and all(s["path"].startswith("runs/predict/") for s in sources)
    for family, schedules in seeds.items():
        assert family in ("E_mech", "E_drug", "coarsened_map") and all(s.shape == (40, 20) for s in schedules)
    assert mods[1].seed_schedules((2, 2), paths) == ({}, [])


def test_v2_outputs_never_exceed_the_citable_v1_robust_worst():
    v2_paths = sorted(glob.glob(str(ROOT / "runs/predict/robust_v2_*.json")))
    if not v2_paths:
        pytest.skip("no v2 outputs yet")
    v1_reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in glob.glob(str(ROOT / "runs/predict/robust_20261205_*.json"))]
    citable = {tuple(r["class_sizes"]): r for r in v1_reports if r["script_sha256"] == V1_CITABLE_SCRIPT_SHA}
    checked = 0
    for path in v2_paths:
        v2 = json.loads(Path(path).read_text(encoding="utf-8"))
        v1 = citable.get(tuple(v2["class_sizes"]))
        if v1 is None:
            continue
        for family in v2["families"]:
            assert v2["families"][family]["robust_mixed"]["worst"] <= v1["families"][family]["robust_mixed"]["worst"] + 1e-9, (path, family)
            checked += 1
    assert checked > 0


def test_predict_writes_the_pre_gate_and_the_extended_grid_for_every_family(mods, cells):
    result = mods[1].predict((3, 1), cells, seeds={}, steps=5, robust_steps=5, horizon=HORIZON)
    assert result["alphas_scanned"] == [0.0, 0.01, 0.03, 0.1, 0.15, 0.2, 0.25, 0.3, 1.0, 3.0]
    for family in ("E_mech", "E_drug"):
        g = result["families"][family]["gates"]
        assert g["classification"] in ("no headroom", "no entropy value", "gate passes") and "extended_grid" in g
        assert set(result["families"][family]["per_alpha"]["class"]) == {f"{a:g}" for a in result["alphas_scanned"]}
    for merge in ("adjacent-pairs", "two-largest"):
        assert "headroom" in result["families"]["coarsened_map"]["merges"][merge]["gates"]
    assert result["families"]["E_mech"]["robust_mixed"]["seeded_schedules"] == 0

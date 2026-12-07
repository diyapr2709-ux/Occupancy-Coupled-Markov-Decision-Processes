"""The robust pre-training predictor (experiments/predict_robust_gap.py) and its scenario cell file."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 12  # past the cell file's pulse quarter, short enough for fast solves


def _module():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import predict_robust_gap
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return predict_robust_gap


@pytest.fixture(scope="module")
def prg():
    return _module()


@pytest.fixture(scope="module")
def cells(prg):
    return prg.load_cells(ROOT / prg.DEFAULT_CELLS)[0]


def test_cell_file_fixes_the_protocol_grid_the_margin_and_the_four_structures(cells):
    assert cells["alphas"] == [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    assert cells["margin_m"] == 0.01 and cells["gates"]["randomisation_value_threshold"] == 2 * cells["margin_m"]
    assert cells["structures"]["dev"] == [[8, 5, 4, 2, 1]]
    assert cells["structures"]["prediction"] == [[5, 4, 3, 3, 3, 2, 2, 1, 1], [5, 3, 2, 1, 1, 1, 1, 1, 1, 1], [3, 3, 2, 1, 1, 1, 1, 1, 1, 1]]


def test_unlisted_structures_and_broken_cell_files_are_refused(prg, cells, tmp_path):
    with pytest.raises(ValueError, match="not listed"):
        prg.structure_role(cells, (2, 2))
    broken = dict(cells, alphas=[0.0, 0.0])
    path = tmp_path / "cells.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct alphas"):
        prg.load_cells(path)


def test_batched_simulator_reproduces_the_mean_field_model_exactly(prg, cells):
    from ocmdp.envs.toy import ToyConfig
    from ocmdp.theory.mean_field import MeanFieldModel

    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        from train_agent import ENV_KWARGS, cross_resistance
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    nominal = prg.build_nominal((3, 1), cells, horizon=HORIZON)
    model = MeanFieldModel(ToyConfig(cross_resistance=cross_resistance((3, 1)), horizon_quarters=HORIZON, **ENV_KWARGS))
    schedule = torch.softmax(torch.randn(5, HORIZON, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64), -1)
    mine = prg.simulate(nominal, prg.nominal_kernel(nominal), schedule)[0]
    assert torch.equal(mine, model.simulate(schedule)[0])


def test_mechanism_scenarios_change_one_mechanism_and_pulses_act_from_their_quarter_on(prg, cells):
    nominal = prg.build_nominal((2, 1), cells, horizon=HORIZON)
    kernel = prg.mechanism_family(nominal, cells)
    assert len(kernel) == 2 * (len(cells["families"]["E_mech"]["kappa_factors"]) + len(cells["families"]["E_mech"]["importation_pulses"]))
    schedule = torch.full((HORIZON, 3), 1.0 / 3, dtype=torch.float64)
    fails = prg.simulate(nominal, kernel, schedule)
    nominal_fails = prg.simulate(nominal, prg.nominal_kernel(nominal), schedule)[0]
    for s, name in enumerate(kernel.names):
        if name.startswith("kappa"):
            changed = torch.nonzero(kernel.kappa[s] != nominal.kappa).flatten().tolist()
            assert changed == [int(name[-1])]
            assert fails[s, 0] == nominal_fails[0] and fails[s, -1] > nominal_fails[-1]  # a faster mechanism shows after the first step
        else:
            quarter = cells["families"]["E_mech"]["importation_pulses"][0]["quarter_index"]
            assert torch.equal(fails[s, :quarter], nominal_fails[:quarter]) and fails[s, quarter] > nominal_fails[quarter]


def test_drug_scenarios_spread_the_on_mechanism_coefficient_and_leave_singletons_alone(prg, cells):
    nominal = prg.build_nominal((3, 1), cells, horizon=HORIZON)
    C = prg.heterogeneous_coefficients(nominal, 0.5, (0, 1))
    assert C[:, 0].tolist() == [1.0, 0.75, 0.5, 0.0] and C[:, 1].tolist() == [0.0, 0.0, 0.0, 1.0]
    kernel = prg.drug_family(nominal, cells)
    assert len(kernel) == 2 * len(cells["families"]["E_drug"]["spreads"])  # "all" and the one multi-drug class, per spread
    masses = torch.full((HORIZON, 2), 0.5, dtype=torch.float64)
    worst = prg.scenario_failures(nominal, kernel, masses @ nominal.assignment("adversarial"))
    best = prg.scenario_failures(nominal, kernel, masses @ nominal.assignment("favourable"))
    assert (worst > best).all()


def test_merge_matrices_partition_the_classes(prg, cells):
    nominal = prg.build_nominal((3, 2, 1, 1, 1), cells, horizon=HORIZON)
    pairs, largest = prg.merge_matrix(nominal, "adjacent-pairs"), prg.merge_matrix(nominal, "two-largest")
    assert pairs.tolist() == [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]]
    assert largest.tolist() == [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
    with pytest.raises(ValueError):
        prg.merge_matrix(nominal, "halves")


def test_equal_class_sizes_give_identical_schedules_in_both_spaces(prg, cells):
    # the drug-entropy bonus sum_j q_j log n_j is the constant log 2 when every class has two drugs
    cells = dict(cells, structures=dict(cells["structures"], dev=[[2, 2]]))
    nominal = prg.build_nominal((2, 2), cells, horizon=HORIZON)
    problems = [{"space": s, "alpha": 0.5, "merge": None} for s in prg.SPACES]
    solved = prg.soft_optimal_schedules(nominal, problems, steps=30, n_random=1, seed=0)
    # the constant's softmax gradient is zero up to roundoff, so the iterates agree to roundoff, not bit for bit
    assert torch.allclose(solved[0]["masses"], solved[1]["masses"], atol=1e-9, rtol=0)
    discounted = sum(0.97**q for q in range(HORIZON))
    assert solved[0]["soft_return"] - solved[1]["soft_return"] == pytest.approx(-0.5 * discounted * math.log(2.0), abs=1e-9)


def test_one_scenario_at_alpha_zero_gives_a_zero_gap(prg, cells):
    nominal = prg.build_nominal((3, 1), cells, horizon=HORIZON)
    problems = [{"space": s, "alpha": 0.0, "merge": None} for s in prg.SPACES]
    solved = prg.soft_optimal_schedules(nominal, problems, steps=30, n_random=1, seed=0)
    table = {s["space"]: prg.evaluate_space(nominal, prg.nominal_kernel(nominal), [s], ("uniform",)) for s in solved}
    assert table["class"]["0"]["worst"] == table["drug"]["0"]["worst"] == table["class"]["0"]["mean"]
    assert torch.equal(solved[0]["masses"], solved[1]["masses"])


def _table(class_rows, drug_rows):
    return {"class": {a: {"worst": w, "mean": m} for a, (w, m) in class_rows.items()}, "drug": {a: {"worst": w, "mean": m} for a, (w, m) in drug_rows.items()}}


def test_gate_logic_follows_the_cell_file_definitions(prg, cells):
    table = _table({"0": (0.30, 0.20), "0.1": (0.25, 0.21), "1": (0.27, 0.195)}, {"0": (0.30, 0.20), "0.1": (0.29, 0.195), "1": (0.28, 0.185)})
    robust_mixed = {"worst": 0.24, "mean_class_entropy": 0.3}
    deterministic = {"worst": 0.27}
    g = prg.gates(table, robust_mixed, deterministic, cells)
    assert g["P1"] is True
    assert g["worst"]["argmin_alpha"] == {"class": "0.1", "drug": "1"}
    assert g["worst"]["predicted_tuned_gap"] == pytest.approx(0.25 - 0.28)
    assert g["worst"]["P2"] is True and g["worst"]["P3"] is True and g["all_hold_on_worst"] is True
    assert g["mean"]["argmin_alpha"] == {"class": "1", "drug": "1"}
    assert g["mean"]["P2"] is False  # 0.20 - 0.195 is below m
    assert g["mean"]["P3"] is False and g["all_hold_on_mean"] is False  # 0.185 - 0.195 favours drug entropy
    assert g["V_rand_minus_V_det"] == pytest.approx(0.03) and g["randomisation_value_at_least_threshold"] is True
    # a deterministic schedule that beats the mixed search counts as the mixed optimum too, so the value is never negative
    g = prg.gates(table, {"worst": 0.30, "mean_class_entropy": 0.3}, deterministic, cells)
    assert g["V_rand_minus_V_det"] == 0.0 and g["robust_optimum"] == "deterministic" and g["randomisation_value_at_least_threshold"] is False
    assert g["P1"] is False  # the deterministic schedule is the robust optimum and has no per-quarter class entropy


def test_mixed_search_from_a_deterministic_start_is_no_worse_than_it(prg, cells):
    nominal = prg.build_nominal((2, 1), cells, horizon=HORIZON)
    kernel = prg.mechanism_family(nominal, cells)
    deterministic = torch.eye(3, dtype=torch.float64)[torch.tensor([0, 2] * (HORIZON // 2))]
    out = prg.robust_mixed_schedule(nominal, kernel, steps=10, n_random=1, seed=0, extra_starts=(deterministic,))
    assert out["worst"] <= float(prg.scenario_failures(nominal, kernel, deterministic).max()) + 1e-12


def test_deterministic_search_returns_one_drug_per_quarter_no_worse_than_its_starts(prg, cells):
    nominal = prg.build_nominal((2, 1), cells, horizon=HORIZON)
    kernel = prg.mechanism_family(nominal, cells)
    start = torch.zeros(HORIZON, dtype=torch.long)
    out = prg.best_deterministic_schedule(nominal, kernel, [start], n_random=1, seed=0, max_sweeps=3)
    schedule = torch.tensor(out["schedule"])
    assert schedule.shape == (HORIZON, 3) and (schedule.sum(-1) == 1).all() and (schedule.amax(-1) == 1).all()
    assert out["worst"] <= float(prg.scenario_failures(nominal, kernel, torch.eye(3, dtype=torch.float64)[start]).max())
    assert out["mean_class_entropy"] == 0.0


def test_predict_writes_every_family_and_its_gates(prg, cells):
    result = prg.predict((3, 1), cells, steps=5, horizon=HORIZON)
    assert set(result["families"]) == {"E_mech", "E_drug", "coarsened_map"}
    for family in ("E_mech", "E_drug"):
        gates = result["families"][family]["gates"]
        assert set(gates["worst"]["argmin_alpha"]) == {"class", "drug"} and isinstance(gates["P1"], bool)
        assert set(result["families"][family]["per_alpha"]["class"]) == {f"{a:g}" for a in cells["alphas"]}
    assert set(result["families"]["coarsened_map"]["merges"]) == {"adjacent-pairs", "two-largest"}
    row = result["families"]["E_drug"]["per_alpha"]["class"]["0"]
    assert row["adversarial"]["worst"] >= row["uniform"]["worst"] >= row["favourable"]["worst"]
    assert set(result["schedules"]) == {"class", "drug", "class[adjacent-pairs]", "class[two-largest]"}

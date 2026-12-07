"""experiments/read_value_of_coupling.py: the addendum rules on synthetic reports. Material size and floor, the amended
growth verdict, merging planner reports with the bit-for-bit reproduction rule, the calibration check, the control as
equivalence, the attributable d(cell) - d(control), divergence scored at uniform, and the reread prediction."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
SEEDS = [10_000 + e for e in range(6)]


@pytest.fixture(scope="module")
def rv():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__("read_value_of_coupling")
    finally:
        sys.path.remove(str(EXPERIMENTS))


def stats(values) -> dict:
    return {"expected_failure_rate": list(map(float, values))}


def result(cell, group, policies, calibration=None) -> dict:
    out = {"cell": cell, "group": group, "policies": {k: stats(v) for k, v in policies.items()}}
    if calibration is not None:
        out["calibration"] = calibration
    return out


def planner_reports(gap_by_lam: dict, uniform_offset: float = 0.1):
    """Two reports on (2, 2), delay 0, noise 0: the first with the aware and uncalibrated replanners and references,
    the second with the calibrated replanner and the aware replanner re-evaluated on one cell."""
    rng = np.random.default_rng(1)
    first, second = [], []
    for lam, g in gap_by_lam.items():
        cell = [[2, 2], lam, 0, 0.0]
        aware = 0.2 + 0.001 * rng.standard_normal(len(SEEDS))
        first.append(result(cell, "aware replanner", {"aware replanner": aware}))
        first.append(result(cell, "memoryless replanner", {"memoryless replanner": aware + 2 * g + 1e-4 * rng.standard_normal(len(SEEDS))}))
        first.append(result(cell, "references", {"greedy": aware + 0.01, "tuned rotation": aware + 0.02, "uniform": aware + uniform_offset}))
        law = {"background": [0.0, 0.0], "response": [0.1, 0.1], "reversion": [0.05, 0.05], "failed": None}
        second.append(result(cell, "calibrated memoryless replanner", {"calibrated memoryless replanner": aware + g + 1e-4 * rng.standard_normal(len(SEEDS))}, law))
        if lam == 0.0:
            second.append(result(cell, "aware replanner", {"aware replanner": aware}))
    return [("a.json", {"evaluation_episode_seeds": SEEDS, "results": first}), ("b.json", {"evaluation_episode_seeds": SEEDS, "results": second})]


def test_material_reading_and_floor(rv):
    assert rv.material([0.002, 0.004], 0.003) == "larger, below material size"
    assert rv.material([0.004, 0.006], 0.003) == "larger, material"
    assert rv.material([-0.006, -0.004], 0.003) == "smaller, material"
    assert rv.material([-0.001, 0.001], 0.003) == "no evidence"
    reports = planner_reports({0.0: 0.0, 0.5: 0.01}, uniform_offset=0.005)
    rates, calibration, problems = rv.merge_planner_reports(reports)
    block = rv.read_planners(rates, calibration)["class sizes [2, 2], noise 0.0"]
    assert all(c["excluded"] for c in block["cells"].values())  # aware gain 0.005 < 0.01


def test_amended_growth_verdict(rv):
    rng = np.random.default_rng(0)
    noise = lambda: 1e-5 * rng.standard_normal(6)  # noqa: E731
    up_with_dip = [("a", 0.00 + noise()), ("b", 0.02 + noise()), ("c", 0.01 + noise()), ("d", 0.03 + noise())]
    assert rv.trend(up_with_dip)["verdict"] == "non-monotone"  # end to end larger, one step smaller: no longer "no evidence"
    assert rv.trend([("a", noise()), ("b", None)])["verdict"] == "incomplete"
    assert rv.trend([(str(i), 0.01 * i + noise()) for i in range(4)])["verdict"] == "grows"


def test_merge_pairs_the_calibrated_replanner_and_reads_growth(rv):
    rates, calibration, problems = rv.merge_planner_reports(planner_reports({0.0: 0.0, 0.5: 0.01, 0.8: 0.02, 0.9: 0.03}))
    assert problems == []
    block = rv.read_planners(rates, calibration)["class sizes [2, 2], noise 0.0"]
    cell = block["cells"]["0.9|0"]
    assert cell["calibrated memoryless replanner"]["mean"] == pytest.approx(0.03, abs=1e-3)
    assert cell["memoryless replanner"]["mean"] == pytest.approx(0.06, abs=1e-3)
    assert cell["calibrated memoryless replanner"]["material_reading"] == "larger, material"
    assert block["growth"]["calibrated memoryless replanner"]["along_lam_by_delay"]["0"]["verdict"] == "grows"
    assert rv.calibration_check(calibration) == {"cells": 1, "max_abs_error": pytest.approx(0.0, abs=1e-15), "passed": True}


def test_a_reproduction_that_differs_withholds_the_calibrated_reading(rv):
    reports = planner_reports({0.0: 0.0, 0.5: 0.01})
    for r in reports[1][1]["results"]:
        if r["group"] == "aware replanner":
            r["policies"]["aware replanner"]["expected_failure_rate"][0] += 1e-12
    rates, calibration, problems = rv.merge_planner_reports(reports)
    assert len(problems) == 1 and "differs" in problems[0]
    assert all("calibrated memoryless replanner" not in r for r in rates.values())


def test_calibration_check_fails_on_a_wrong_law(rv):
    wrong = {"background": [0.0, 0.0], "response": [0.1, 0.1 + 1e-6], "reversion": [0.05, 0.05], "failed": None}
    assert rv.calibration_check({(((2, 2), 0.0, 0, 0.0), "calibrated memoryless replanner"): wrong})["passed"] is False
    assert rv.calibration_check({(((2, 2), 0.0, 3, 0.0), "calibrated delay-aware replanner"): wrong})["passed"] is False
    assert rv.calibration_check({(((2, 2), 0.0, 3, 0.0), "calibrated memoryless replanner"): wrong})["cells"] == 0  # not exact there


def test_delay_aware_gaps_and_check(rv):
    aware = np.array([0.20, 0.21, 0.22, 0.23])
    rates = {((2, 2), 0.0, 1, 0.0): {"aware replanner": aware, "delay-aware replanner": aware.copy(), "uniform": aware + 0.1,
                                    "memoryless replanner": aware + 0.01},
             ((2, 2), 0.8, 1, 0.0): {"aware replanner": aware, "delay-aware replanner": aware + 0.004, "uniform": aware + 0.1,
                                    "memoryless replanner": aware + np.array([0.010, 0.011, 0.009, 0.010])}}  # fmt: skip
    assert rv.delay_aware_check(rates) == {"cells": 1, "passed": True}
    cell = rv.read_planners(rates, {})["class sizes [2, 2], noise 0.0"]["cells"]["0.8|1"]
    assert cell["delay-aware replanner"]["mean"] == pytest.approx(0.004)
    assert cell["memoryless replanner minus delay-aware replanner"]["mean"] == pytest.approx(0.006)
    rates[((2, 2), 0.0, 1, 0.0)]["delay-aware replanner"] = aware + 1e-12
    assert rv.delay_aware_check(rates)["passed"] is False


def ablation_report(control_d: float, gap: dict, diverge_plain_seed: int | None = None) -> dict:
    runs = []
    rng = np.random.default_rng(3)
    for cell, g in {"0.0:0": control_d, **gap}.items():
        lam, delay = float(cell.split(":")[0]), int(cell.split(":")[1])
        for seed in range(6):
            full = 0.14 + 0.002 * rng.standard_normal()
            for view, value in (("full", full), ("plain-mdp", full + g + 1e-4 * rng.standard_normal())):
                run = {"variant": "oc-sac", "view": view, "lam": lam, "delay": delay, "sigma": 0.0, "seed": seed}
                if view == "plain-mdp" and seed == diverge_plain_seed and cell == "0.9:3":
                    run["diverged"] = "nan"
                else:
                    run["expected_failure_rate"] = [value] * 3
                runs.append(run)
    base = {"uniform": stats([0.25] * 3), "oracle[replans every quarter]": stats([0.13] * 3), "greedy": stats([0.16] * 3)}
    return {"runs": runs, "baselines": {"0.0": {c: base for c in ["0.0:0", *gap]}}}


def test_ablation_control_holds_and_the_prediction_reads_through_the_control(rv):
    out = rv.read_ablation(ablation_report(0.0, {"0.8:1": 0.01, "0.9:3": 0.02}))["noise 0.0, oc-sac"]
    assert out["control"] == "holds"  # 90% interval inside +/- 0.05 * 0.12 = 0.006
    assert out["attributable_d_minus_control"]["0.9:3"]["reading"] == "larger, material"
    assert out["prediction_holds"] is True


def test_ablation_control_that_differs_blocks_the_prediction(rv):
    out = rv.read_ablation(ablation_report(0.01, {"0.8:1": 0.01, "0.9:3": 0.02}))["noise 0.0, oc-sac"]
    assert out["control"] == "fails" and out["prediction_holds"] is False


def test_an_immaterial_control_effect_holds_and_is_named(rv):
    out = rv.read_ablation(ablation_report(0.004, {"0.8:1": 0.01, "0.9:3": 0.02}))["noise 0.0, oc-sac"]
    assert out["control"] == "holds" and out["cells"]["0.0:0"]["control_nonzero"]
    assert out["attributable_d_minus_control"]["0.8:1"]["mean"] == pytest.approx(0.006, abs=1e-3)


def test_diverged_runs_are_scored_at_uniform_beside_the_main_reading(rv):
    out = rv.read_ablation(ablation_report(0.0, {"0.8:1": 0.01, "0.9:3": 0.0}, diverge_plain_seed=2))["noise 0.0, oc-sac"]
    cell = out["cells"]["0.9:3"]
    assert cell["n"] == 5 and cell["reading"] == "no evidence"
    assert cell["diverged_scored_at_uniform"]["mean"] > cell["mean"]
    assert cell["runs_learned"] == {"full": "6 of 6", "plain-mdp": "5 of 6"} and cell["learned_counts_differ"]


def test_cli_writes_new_files_only(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(planner_reports({0.0: 0.0, 0.5: 0.01})[0][1]))
    cmd = [sys.executable, "experiments/read_value_of_coupling.py", "--planner", str(tmp_path / "a.json"), "--out", str(tmp_path)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(list(tmp_path.glob("addendum_*.txt"))) == 1 and len(list(tmp_path.glob("addendum_*.json"))) == 1
    assert "memoryless replanner" in result.stdout and "calibrated memoryless replanner" in result.stdout


def test_native_view_is_read_against_full_and_against_the_zeroed_view(rv):
    report = ablation_report(0.0, {"0.8:1": 0.01, "0.9:3": 0.02})
    native = [{**r, "view": "plain-mdp-native", "expected_failure_rate": [v + 0.001 for v in r["expected_failure_rate"]]}
              for r in report["runs"] if r["view"] == "plain-mdp"]  # fmt: skip
    report["runs"] += native
    out = rv.read_ablation(report)
    assert set(out) == {"noise 0.0, oc-sac", "noise 0.0, oc-sac, plain-mdp-native minus full", "noise 0.0, oc-sac, plain-mdp-native minus plain-mdp"}
    against_zeroed = out["noise 0.0, oc-sac, plain-mdp-native minus plain-mdp"]["cells"]["0.8:1"]
    assert against_zeroed["mean"] == pytest.approx(0.001) and against_zeroed["contrast"] == "plain-mdp-native minus plain-mdp"
    assert out["noise 0.0, oc-sac"]["cells"]["0.8:1"]["contrast"] == "plain-mdp minus full"

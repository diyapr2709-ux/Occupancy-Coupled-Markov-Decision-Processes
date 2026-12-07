"""experiments/line_b_secondaries.py on synthetic test reports: the argmax contrast and its pooled-worst imputation, runs learned and the
exact McNemar test, the learned-only contrast, the realised entropy share, the share of U - R, the headroom, the detectable difference,
the mean-field prediction's matching and pin check, and the command line's new output file."""

import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_score_line_b import JITTER, R, SHARED, U, _report, _selection

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
PIN = "b" * 64
T975_9, T80_9 = 2.262157, 0.883404  # Student-t quantiles at 9 degrees of freedom, from published tables


def _module():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__("line_b_secondaries")
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture
def ls():
    return _module()


def _primary_rate(variant, sigma, k):
    """OC-SAC: SAC's 0.33 plus a jitter, diverged on the last seed; SAC: 0.33, except 0.395 (below half the replanner's gain at noise 0) on seed 8."""
    if variant == "oc-sac":
        return None if k == 9 else 0.33 + 0.002 * JITTER[k]
    return 0.395 if k == 8 else 0.33


def _augment(report):
    """Add what the secondaries read: argmax and discounted rates, own entropy, the entropy range, evaluation temperatures, reward scale, a planner."""
    for variant, config in report["sac_config"].items():
        config["reward_scale"] = 10.0
    for run in report["runs"]:
        if "diverged" in run:
            continue
        rate = run["expected_failure_rate"][0]
        config = report["sac_config"][run["variant"]]
        run |= {"argmax": {"expected_failure_rate": [rate + 0.01, rate + 0.01]}, "discounted_failure_rate": [rate, rate],
                "policy_entropy": {"action": 1.5, "within_class": 0.5},
                "entropy_range": {"floor": 0.0, "maximum": math.log(5) if run["variant"] == "oc-sac" else math.log(20)},
                "alpha_at_evaluation": config["alpha"] if config["temperature"] == "fixed" else 0.05}  # fmt: skip
    for sigma, base in report["baselines"].items():
        for rates in base.values():
            rates["discounted_failure_rate"] = list(rates["expected_failure_rate"])
        base["oracle"] = {"expected_failure_rate": [R[float(sigma)] - 0.01] * 2, "discounted_failure_rate": [R[float(sigma)] - 0.01] * 2}
    return report


def _world():
    selection = _selection()
    selection["shared_settings"] = {**SHARED, "reward_scale": 10.0}
    rates = {"primary": _primary_rate}
    reports = [_augment(_report(arm, rates.get(arm["arm"], lambda v, s, k: 0.33 + (0.001 * JITTER[k] if v == "oc-sac" else 0.0)),
                                f"train_test_{arm['arm']}.json")) for arm in selection["arms"]]  # fmt: skip
    return selection, reports


def _prediction(report_name="train_test_matched-oc-sac.json", alphas=(0.1, 0.1), predicted=-0.0002, dirty=False):
    return {"_path": "predict_x.json", "args": {"from_report": f"runs/train/{report_name}"}, "class_sizes": [8, 5, 4, 2, 1],
            "predictions": [{"alphas": {"class entropy": alphas[0], "drug entropy": alphas[1]}, "class entropy minus drug entropy": predicted}],
            "git": {"commit": "a" * 40, "dirty": dirty}}  # fmt: skip


def _run(ls, predictions=(), sha_at=lambda commit: PIN):
    selection, reports = _world()
    return ls.secondaries(selection, reports, list(predictions), PIN, sha_at=sha_at)


def test_mcnemar_is_the_exact_two_sided_binomial_test_on_the_discordant_seeds(ls):
    assert ls.mcnemar(0, 0) == 1.0
    assert ls.mcnemar(5, 0) == pytest.approx(2 / 32)
    assert ls.mcnemar(3, 1) == pytest.approx(2 * 5 / 16)
    assert ls.mcnemar(1, 1) == 1.0


def test_learned_counts_mcnemar_and_the_learned_only_contrast(ls):
    _, result = _run(ls)
    row = result["arms"]["primary"]["by_noise"]["0.0"]
    table = row["learned"]
    assert table["oc-sac"]["learned"] == 9 and table["sac"]["learned"] == 9  # OC-SAC diverged on seed 9; SAC below half the gain on seed 8
    assert (table["oc_sac_only"], table["sac_only"]) == (1, 1) and table["mcnemar_p"] == 1.0
    assert table["both"] == list(range(1000, 1008))
    only = row["learned_only"]
    assert only["seeds"] == 8 and only["mean"] == pytest.approx(0.002 * np.mean(JITTER[:8]))


def test_argmax_contrast_imputes_a_diverged_run_at_the_pooled_worst_argmax(ls):
    _, result = _run(ls)
    argmax = result["arms"]["primary"]["by_noise"]["0.0"]["argmax"]
    oc = [0.33 + 0.002 * j + 0.01 for j in JITTER[:9]] + [0.395 + 0.01]  # SAC's seed-8 argmax 0.405 is the worst, above uniform 0.40
    sac = [0.33 + 0.01] * 8 + [0.395 + 0.01, 0.33 + 0.01]
    assert argmax["oc-sac"]["mean"] == pytest.approx(np.mean(oc))
    assert argmax["difference"]["mean"] == pytest.approx(np.mean(np.subtract(oc, sac)))


def test_gap_share_headroom_and_detectable_difference(ls):
    _, result = _run(ls)
    row = result["arms"]["primary"]["by_noise"]["0.0"]
    oc = [0.33 + 0.002 * j for j in JITTER[:9]] + [U[0.0]]  # the primary metric's pooled worst for the diverged run is uniform here
    sac = [0.33] * 8 + [0.395, 0.33]
    d = np.subtract(oc, sac)
    assert row["gap_share"]["u_minus_r"] == pytest.approx(U[0.0] - R[0.0])
    assert row["gap_share"]["mean"] == pytest.approx(np.mean(d) / (U[0.0] - R[0.0]))
    own_oc = [0.33 + 0.002 * j for j in JITTER[:9]] + [U[0.0]]  # own statistics: max(uniform, the agent's own worst completed run)
    head = row["headroom"]["oc-sac"]
    assert head["oracle[replans every quarter]"]["mean"] == pytest.approx(np.mean(own_oc) - R[0.0])
    assert head["oracle"]["mean"] == pytest.approx(np.mean(own_oc) - (R[0.0] - 0.01))
    assert row["headroom"]["oc_sac_mean_for_d_at_minus_m_minus_replanner"] == pytest.approx(np.mean(sac) - 0.01 - R[0.0])
    expected = (T975_9 + T80_9) * np.std(d, ddof=1) / math.sqrt(10)
    assert row["detectable"]["difference"] == pytest.approx(expected, rel=1e-5)
    assert "headroom" not in result["arms"]["primary"]["by_noise"]["0.2"]


def test_realised_entropy_share_is_in_each_agents_own_space(ls):
    _, result = _run(ls)
    share = result["arms"]["primary"]["by_noise"]["0.0"]["entropy_share"]
    assert share["oc-sac"]["realised_share"] == pytest.approx(0.1 * 1.0 / 10.0)  # class entropy: action minus within-class
    assert share["oc-sac"]["bound"] == pytest.approx(0.1 * math.log(5) / 10.0)
    assert share["sac"]["alpha"] == pytest.approx(0.05)  # a learned temperature: its mean at evaluation
    assert share["sac"]["realised_share"] == pytest.approx(0.05 * 1.5 / 10.0)  # drug entropy: the action entropy


def test_prediction_is_matched_to_its_report_and_checked_against_the_pin(ls):
    _, result = _run(ls, [_prediction()])
    arms = result["arms"]
    assert arms["primary"]["mean_field_prediction"]["status"].startswith("not computed: an agent's critic carries no entropy")
    assert arms["matched-sac"]["mean_field_prediction"]["status"].startswith("not computed: an agent's critic carries no entropy")
    computed = arms["matched-oc-sac"]["mean_field_prediction"]
    assert computed["status"] == "computed" and computed["predicted"] == -0.0002
    lo, hi = computed["measured_ci95"]
    assert computed["inside_measured_ci95"] == (lo <= -0.0002 <= hi)
    refused = _run(ls, [_prediction()], sha_at=lambda commit: "c" * 64)[1]["arms"]["matched-oc-sac"]["mean_field_prediction"]
    assert refused["status"].startswith("refused: the predictor")
    for wrong in (_prediction(alphas=(0.1, 0.2)), _prediction(dirty=True), _prediction(report_name="train_test_primary.json")):
        status = _run(ls, [wrong])[1]["arms"]["matched-oc-sac"]["mean_field_prediction"]["status"]
        assert status == "not computed: 0 prediction files match this report"


def test_the_scorers_report_checks_run_first(ls):
    selection, reports = _world()
    broken = copy.deepcopy(reports)
    broken[0]["git"]["dirty"] = True
    with pytest.raises(ValueError, match="uncommitted code"):
        ls.secondaries(selection, broken, [], PIN)


def test_command_line_writes_a_new_file_and_ends_with_the_result(tmp_path):
    selection, reports = _world()
    prereg = tmp_path / "prereg.yaml"
    prereg.write_text(f"pins: >\n    experiments/predict_entropy_gap.py  {PIN}\n", encoding="utf-8")
    reports[0]["prereg_sha256"] = hashlib.sha256(prereg.read_bytes()).hexdigest()
    paths = []
    for report in reports:
        path = tmp_path / Path(report.pop("_path")).name
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    (tmp_path / "selection.txt").write_text("val selection\n" + json.dumps(selection) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(EXPERIMENTS / "line_b_secondaries.py"), "--selection", str(tmp_path / "selection.txt"),
                           "--prereg", str(prereg), "--out", str(out), "--reports", *paths], capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 0, done.stderr
    (written,) = list(out.glob("secondaries_*.txt"))
    lines = written.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("script experiments/line_b_secondaries.py sha256 ")
    assert any("exact McNemar test" in line for line in lines)
    assert set(json.loads(lines[-1])["arms"]) == {"primary", "matched-oc-sac", "matched-sac"}
    prereg.write_text("no pin\n", encoding="utf-8")
    refused = subprocess.run([sys.executable, str(EXPERIMENTS / "line_b_secondaries.py"), "--selection", str(tmp_path / "selection.txt"),
                              "--prereg", str(prereg), "--out", str(out), "--reports", *paths], capture_output=True, text=True)  # fmt: skip
    assert refused.returncode == 1 and "must pin" in refused.stderr

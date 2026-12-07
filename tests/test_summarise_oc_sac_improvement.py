"""experiments/summarise_oc_sac_improvement.py: the pre-fixed readings of the 2026-12-06 bake-offs and comparator table."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import summarise_oc_sac_improvement as s  # noqa: E402

REPLANNER = "oracle[replans every quarter]"


def run(variant, seed, rate, early=0.3, initial="i", final=None, **extra):
    return {"variant": variant, "seed": seed, "sigma": 0.0, "expected_failure_rate": [rate, rate], "learning_curve": [early] * 6 + [rate] * 6,
            "argmax": {"expected_failure_rate": [rate - 0.01, rate - 0.01]},
            "parameter_sha256": {"initial": initial, "final": final or f"{variant}{seed}{rate}"}, **extra}  # fmt: skip


def report(runs, variants=("oc-sac", "sac"), fingerprint="f"):
    return {"platform_fingerprint": fingerprint, "variants": {v: {} for v in variants}, "runs": runs,
            "baselines": {"0.0": {"uniform": {"expected_failure_rate": [0.25]}, REPLANNER: {"expected_failure_rate": [0.12]}}}}  # fmt: skip


SEEDS = range(6)
OFF = report([run(v, k, 0.15 + 0.001 * k) for v in ("oc-sac", "sac") for k in SEEDS])


def test_an_option_that_lowers_failure_for_both_agents_is_kept():
    on = report([run(v, k, 0.14 + 0.001 * k + 0.0002 * (k % 2)) for v in ("oc-sac", "sac") for k in SEEDS])
    result = s.bakeoff(OFF, on, "n_step=3")
    assert result["fingerprints_equal"] and result["keep"]
    for agent in ("oc-sac", "sac"):
        assert result["agents"][agent]["final"] == "better" and result["agents"][agent]["sample_efficiency"] == "neutral"
        assert result["agents"][agent]["initial_weights_equal"]


def test_an_option_that_is_neutral_for_one_agent_and_faster_for_neither_is_dropped():
    on = report([run("oc-sac", k, 0.14 + 0.001 * k + 0.0002 * (k % 2)) for k in SEEDS] + [run("sac", k, 0.15 + 0.001 * k + 0.001 * (-1) ** k) for k in SEEDS])
    result = s.bakeoff(OFF, on, "critic_norm=layer")
    assert result["agents"]["sac"]["final"] == "neutral" and result["agents"]["sac"]["sample_efficiency"] == "neutral"
    assert not result["keep"]


def test_a_neutral_but_faster_option_is_kept_and_a_divergence_drops_it():
    faster = [run(v, k, 0.15 + 0.001 * k + 0.0005 * (-1) ** k, early=0.25 + 0.001 * (k % 2)) for v in ("oc-sac", "sac") for k in SEEDS]
    result = s.bakeoff(OFF, report(faster), "n_step=3")
    assert all(a["final"] == "neutral" and a["sample_efficiency"] == "faster" for a in result["agents"].values()) and result["keep"]
    diverged = faster[:-1] + [{"variant": "sac", "seed": 5, "sigma": 0.0, "diverged": "critic loss is not finite"}]
    assert not s.bakeoff(OFF, report(diverged), "n_step=3")["keep"]


def test_the_table_checks_the_reference_against_l1_and_tests_mechanism_level_equivalence_in_both_modes():
    on_runs = [r for r in OFF["runs"] if r["variant"] == "oc-sac"] + [run("mech-sac", k, 0.15 + 0.001 * k + 0.0003 * (-1) ** k) for k in SEEDS]
    result = s.table(OFF, report(on_runs, variants=("oc-sac", "mech-sac")))
    assert result["check_a_oc_sac_reproduces_L1"] and result["mech_sac_equivalence"]["equivalent"]  # differences of 0.0003 against m = 0.01
    assert result["rows"]["mech-sac"]["minus_oc_sac"]["argmax"]["mean"] == pytest.approx(result["rows"]["mech-sac"]["minus_oc_sac"]["mean"])
    assert set(result["rows"]) == {"oc-sac", "sac (from L1)", "mech-sac"}
    assert result["rows"]["oc-sac"]["runs_learned"] == 6 and result["rows"]["sac (from L1)"]["minus_oc_sac"]["mean"] == pytest.approx(0.0)
    moved = [dict(r, parameter_sha256={"initial": "i", "final": "other"}) if r["variant"] == "oc-sac" and r["seed"] == 0 else r for r in on_runs]
    assert not s.table(OFF, report(moved, variants=("oc-sac", "mech-sac")))["check_a_oc_sac_reproduces_L1"]


def test_the_script_writes_a_new_reading_and_never_overwrites_one(tmp_path):
    off, on = tmp_path / "off.json", tmp_path / "on.json"
    off.write_text(json.dumps(OFF))
    on.write_text(json.dumps(report([run(v, k, 0.14 + 0.001 * k + 0.0002 * (k % 2)) for v in ("oc-sac", "sac") for k in SEEDS])))
    cmd = [sys.executable, "experiments/summarise_oc_sac_improvement.py", "bakeoff", "--off", str(off), "--on", str(on), "--option", "n_step=3",
           "--out", str(tmp_path / "out")]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "keep: True" in result.stdout and len(list((tmp_path / "out").glob("bakeoff_n_step-3_*.txt"))) == 1


def test_the_table_pairs_state_sac_with_sac_and_keeps_a_row_whose_runs_all_diverged():
    on_runs = [r for r in OFF["runs"] if r["variant"] == "oc-sac"] + [run("state-sac", k, 0.16 + 0.001 * k + 0.0003 * (-1) ** k) for k in SEEDS]
    on_runs += [{"variant": "double-dqn", "seed": k, "sigma": 0.0, "diverged": "DQN loss is not finite"} for k in SEEDS]
    result = s.table(OFF, report(on_runs, variants=("oc-sac", "state-sac", "double-dqn")))
    assert result["state_sac_minus_sac"]["mean"] == pytest.approx(0.01) and result["state_sac_minus_sac"]["n"] == 6
    assert result["rows"]["double-dqn"] == {"runs": 6, "diverged": 6, "runs_learned": 0, "minus_oc_sac": None}
    assert result["mech_sac_equivalence"] is None
    assert "every run diverged" in "\n".join(s.lines_for("table", result, []))

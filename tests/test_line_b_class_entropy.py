"""experiments/line_b_class_entropy.py: class entropy as action minus within-class entropy, per agent and noise level, with
diverged runs counted and not imputed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def _module():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__("line_b_class_entropy")
    finally:
        sys.path.remove(str(EXPERIMENTS))


def _report():
    runs = []
    for variant, (action, within) in (("oc-sac", (1.0, 0.25)), ("sac", (2.0, 1.5))):
        for sigma in (0.0, 0.2):
            for seed, jitter in ((1000, 0.1), (1001, -0.1)):
                runs.append({"variant": variant, "sigma": sigma, "seed": seed, "policy_entropy": {"action": action + jitter, "within_class": within}})
    runs.append({"variant": "sac", "sigma": 0.2, "seed": 1002, "diverged": "critic loss is not finite"})
    return {"args": {"seeds": [1000, 1001, 1002]}, "runs": runs}


def test_class_entropy_is_action_minus_within_class_and_diverged_runs_are_counted():
    rows = {(r["variant"], r["sigma"]): r for r in _module().class_entropy(_report())}
    assert rows[("oc-sac", 0.0)]["mean"] == pytest.approx(0.75)
    assert rows[("sac", 0.0)]["mean"] == pytest.approx(0.5)
    assert rows[("sac", 0.2)]["runs"] == 3 and rows[("sac", 0.2)]["completed"] == 2
    lo, hi = rows[("oc-sac", 0.0)]["ci95"]
    assert lo < 0.75 < hi


def test_command_line_prints_one_line_per_agent_and_noise(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_report()))
    done = subprocess.run([sys.executable, str(EXPERIMENTS / "line_b_class_entropy.py"), str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert len(done.stdout.splitlines()) == 5 and "2 of 3 runs completed" in done.stdout

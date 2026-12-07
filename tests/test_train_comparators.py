"""experiments/train_comparators.py: a reference and a comparator trained on paired seeds, reported with the mechanism-space null."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINY = ["learning_starts=48", "batch_size=32", "hidden_dim=16", "dual_update_every=40"]


def test_driver_pairs_the_agents_and_reports_the_mechanism_null(tmp_path):
    cmd = [sys.executable, "experiments/train_comparators.py", "--tier", "dev", "--condition", "c-given", "--class-sizes", "2", "1",
           "--seeds", "0", "1", "--quarters", "240", "--episodes", "2", "--workers", "1", "--comparator", "mech-sac",
           "--set", "temperature=fixed", "alpha=0.1", *TINY, "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OCMDP_CANARY": "tiny"})
    assert result.returncode == 0, result.stderr
    (report_path,) = tmp_path.glob("comparators_*.json")
    report = json.loads(report_path.read_text())
    assert report["variants"] == {"oc-sac": {"entropy": "pushforward"}, "mech-sac": {"entropy": "pushforward", "actor": "class"}}
    runs = {(r["variant"], r["seed"]): r for r in report["runs"]}
    assert set(runs) == {("oc-sac", 0), ("oc-sac", 1), ("mech-sac", 0), ("mech-sac", 1)}
    for seed in (0, 1):  # the same seed gives both agents the same initial weights
        assert runs[("oc-sac", seed)]["parameter_sha256"]["initial"] == runs[("mech-sac", seed)]["parameter_sha256"]["initial"]
        assert runs[("oc-sac", seed)]["checkpoints"][0]["path"].endswith(f"oc-sac_sigma0.0_seed{seed}_q240.pt")
    summary = report["summary"]["0.0"]
    assert set(summary["baselines"]) == {"uniform", "uniform-over-mechanisms", "oracle[replans every quarter]"}
    paired = summary["mech-sac minus oc-sac (paired by seed)"]
    assert paired["n"] == 2 and len(paired["ci95"]) == 2 and summary["mech-sac"]["runs"] == 2
    assert "mech-sac - oc-sac" in result.stdout


def test_driver_refuses_other_tiers_and_an_identical_pair(tmp_path):
    base = [sys.executable, "experiments/train_comparators.py", "--condition", "c-given", "--out", str(tmp_path)]
    assert subprocess.run([*base, "--tier", "val", "--comparator", "sac"], cwd=ROOT, capture_output=True).returncode != 0
    assert subprocess.run([*base, "--tier", "dev", "--comparator", "oc-sac"], cwd=ROOT, capture_output=True).returncode != 0

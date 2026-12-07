"""experiments/evaluate_critic_greedy.py: stage 1 of the noise-gap diagnosis, end to end on a tiny comparator launch."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_critic_greedy as ecg  # noqa: E402


def test_the_reading_follows_the_fixed_rule():
    gap = {"mean": 0.01}
    assert ecg.reading({"mean": -0.006, "ci95": [-0.008, -0.004]}, gap) == "actor-limited"
    assert ecg.reading({"mean": -0.002, "ci95": [-0.003, -0.001]}, gap) == "partly actor-limited"
    assert ecg.reading({"mean": 0.0, "ci95": [-0.001, 0.001]}, gap) == "critic-limited"
    assert ecg.reading({"mean": 0.003, "ci95": [0.001, 0.005]}, gap) == "critic-limited"


def test_a_tiny_launch_is_recomputed_exactly_and_read_in_three_modes(tmp_path):
    env = {**os.environ, "OCMDP_CANARY": "tiny"}
    train = [sys.executable, "experiments/train_comparators.py", "--tier", "dev", "--condition", "c-given", "--class-sizes", "2", "1",
             "--seeds", "0", "1", "--sigmas", "0.2", "--quarters", "240", "--episodes", "2", "--workers", "1", "--comparator", "sac",
             "double-dqn", "--set", "temperature=fixed", "alpha=0.1", "learning_starts=48", "batch_size=32", "hidden_dim=16",
             "dual_update_every=40", "--set-comparator", "double-dqn:batch_size=16", "double-dqn:hidden_dim=16", "--out", str(tmp_path)]  # fmt: skip
    assert subprocess.run(train, cwd=ROOT, capture_output=True, env=env).returncode == 0
    (report,) = tmp_path.glob("comparators_*.json")
    cmd = [sys.executable, "experiments/evaluate_critic_greedy.py", str(report), "--dqn-report", str(report), "--sigmas", "0.2",
           "--workers", "1", "--out", str(tmp_path / "out")]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    (reading,) = (tmp_path / "out").glob("noise_gap_stage1_*.json")
    data = json.loads(reading.read_text())
    assert all(r["recomputation_ok"] for r in data["runs"]) and len(data["runs"]) == 4  # oc-sac and sac, two seeds
    for row in data["summary"].values():
        assert set(row) >= {"sampled", "argmax", "critic-greedy", "critic_greedy_minus_sampled", "sampled_minus_double_dqn", "reading"}

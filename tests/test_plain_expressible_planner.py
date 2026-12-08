"""experiments/check_plain_expressible_planner.py: the planner's action is history-free, and P* gives one drug per quarter."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import check_plain_expressible_planner as check  # noqa: E402
from train_agent import committed_per_quarter, make_env  # noqa: E402

from ocmdp.eval.rollout import rollout  # noqa: E402

SETTINGS = {"steps": 20, "refine_steps": 5, "n_random": 2}


def test_a_used_planner_and_a_fresh_one_choose_alike_at_the_same_state():
    env = make_env(0.0, (2, 2), delay=1, lam=0.8)

    class Checking(check.FreshMemorylessReplanner):
        def probs(self, obs, info):
            p = super().probs(obs, info)
            if info["quarter"] in (1, 3, 7) and info["quarter"] not in self.checked:
                fresh = check.FreshMemorylessReplanner(self.env, **SETTINGS)
                np.testing.assert_array_equal(fresh.probs(obs, info), p)
                self.checked.add(info["quarter"])
            return p

    policy = Checking(env, **SETTINGS)
    policy.checked = set()
    rollout(env, policy, seed=10_000)
    assert policy.checked == {1, 3, 7}


def test_p_star_gives_one_drug_per_quarter():
    env = make_env(0.0, (2, 2), delay=1, lam=0.8)
    log = rollout(env, committed_per_quarter(check.FreshMemorylessReplanner(env, **SETTINGS)), seed=10_000)
    for q in np.unique(log.decision_quarter):
        assert len(np.unique(log.actions[log.decision_quarter == q])) == 1


def test_readings_follow_the_rule():
    assert check.reading_plain([0.001, 0.02]).startswith("the plain view admits")
    assert check.reading_plain([-0.001, 0.02]) == "not separated at n = 10"
    assert check.reading_full([0.001, 0.02]).startswith("a plain-expressible policy fails less")
    assert check.reading_full([-0.02, -0.001]).startswith("the full-view learners beat")
    assert check.reading_full([-0.02, 0.001]) == "not separated at n = 10"

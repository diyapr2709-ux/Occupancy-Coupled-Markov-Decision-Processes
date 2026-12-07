"""experiments/learned_model.py: the rebuilt occupancy recursion is the environment's, the profile fit recovers the true
model exactly from noise-free trajectories, the learner given the true model acts as the aware replanner, and the
reading's identifiability summary and exactness check follow addendum 5."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FAST = dict(steps=20, refine_steps=5, n_random=2)


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def lm():
    return _module("learned_model")


@pytest.fixture(scope="module")
def train_agent():
    return _module("train_agent")


@pytest.fixture(scope="module")
def rv():
    return _module("read_value_of_coupling")


def test_rebuilt_occupancy_is_the_environments(lm):
    from ocmdp.core.occupancy import OccupancyMeasure

    rng = np.random.default_rng(0)
    shares = rng.dirichlet(np.ones(4), size=12)
    mu0 = rng.dirichlet(np.ones(4))
    for delay in (0, 1, 3):
        paths = lm.occupancy_paths(mu0, shares, np.array([0.0, 0.5, 0.9]), delay)
        for i, lam in enumerate((0.0, 0.5, 0.9)):
            measure = OccupancyMeasure(4, lam, delay, init=mu0)
            expected = np.stack([measure.update(d) for d in shares])
            np.testing.assert_allclose(paths[i], expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("lam, delay", [(0.0, 0), (0.8, 1), (0.9, 3)])
def test_fit_recovers_the_true_model_from_noise_free_exploration(lm, train_agent, lam, delay):
    env = train_agent.make_env(0.0, (2, 2), delay=delay, lam=lam)
    learned = lm.learn(env, 2, 50)
    fit = learned["fit"]
    assert fit["failed"] is None and fit["delay"] == delay and fit["lam"] == lam
    np.testing.assert_allclose(fit["kappa"], 0.10, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["delta"], 0.05, rtol=0, atol=1e-9)
    assert set(learned["subsets"]) == {"1", "2"} and all(s["recovered"] for s in learned["subsets"].values())
    assert learned["truth"] == {"lam": lam, "delay": delay, "kappa": [0.1, 0.1], "delta": [0.05, 0.05]}
    assert learned["episode_seeds"] == [10_050, 10_051]


def test_learner_given_the_true_model_acts_as_the_aware_replanner(lm):
    from ocmdp.baselines.oracle import FullInformationOracle
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
    from ocmdp.eval.rollout import rollout

    for lam, delay, sigma in ((0.8, 1, 0.0), (0.9, 3, 0.2)):
        config = ToyConfig.paired(lam=lam, delay=delay, horizon_quarters=6, decisions_per_quarter=5, expected_reward=True,
                                  markov_observation=True, r0_spread=0.04, mu0_spread=0.5, resistance_noise=sigma)  # fmt: skip
        env = ToyOCMDPEnv(config)
        truth = {"kappa": [0.1, 0.1], "delta": [0.05, 0.05], "lam": lam, "delay": delay}
        aware = rollout(env, FullInformationOracle(env, replan_every=1, **FAST), 10_000)
        learner = rollout(env, lm.LearnedModelReplanner(env, truth, **FAST), 10_000)
        assert np.array_equal(aware.actions, learner.actions)
        np.testing.assert_allclose(aware.fail_prob, learner.fail_prob, rtol=0, atol=0)


def test_learner_never_reads_the_environments_running_occupancy(lm):
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
    from ocmdp.eval.rollout import rollout

    config = ToyConfig.paired(lam=0.8, delay=1, horizon_quarters=4, decisions_per_quarter=5, expected_reward=True, markov_observation=True)
    env = ToyOCMDPEnv(config)
    wrong = {"kappa": [0.1, 0.1], "delta": [0.05, 0.05], "lam": 0.3, "delay": 2}
    planner = lm.LearnedModelReplanner(env, wrong, **FAST)
    seen = []
    original = planner.tracked_state

    def spy(e):
        state = original(e)
        seen.append((e.unwrapped.state()["quarter"], state))
        return state

    planner.tracked_state = spy
    rollout(env, planner, 10_000)
    quarter, state = seen[-1]
    assert quarter == 3 and len(state.pending) == 2  # its own delay, not the environment's
    assert not np.allclose(state.occupancy.numpy(), env.unwrapped.occupancy.value)


def test_learning_summary_and_exactness_check(rv):
    def learned(flags, fit_lam=0.8):
        subsets = {str(n): {"recovered": f} for n, f in zip((1, 2, 5, 10, 20), flags)}
        fit = {"delay": 1, "lam": fit_lam, "kappa": [0.1, 0.1], "delta": [0.05, 0.05], "failed": None}
        return {"fit": fit, "truth": {"lam": 0.8, "delay": 1, "kappa": [0.1, 0.1], "delta": [0.05, 0.05]}, "subsets": subsets}

    assert rv.learning_summary(learned([False, True, True, True, True]))["episodes_needed"] == 2
    assert rv.learning_summary(learned([True, False, True, True, True]))["episodes_needed"] == 5
    assert rv.learning_summary(learned([True, True, True, True, False]))["episodes_needed"] is None
    key = ((2, 2), 0.8, 1, 0.0)
    assert rv.learner_check({(key, "model-learning replanner"): learned([True] * 5)}) == {"cells": 1, "failures": [], "passed": True}
    assert rv.learner_check({(key, "model-learning replanner"): learned([True] * 5, fit_lam=0.81)})["passed"] is False
    assert rv.learner_check({(((2, 2), 0.8, 1, 0.2), "model-learning replanner"): learned([True] * 5, fit_lam=0.81)})["cells"] == 0

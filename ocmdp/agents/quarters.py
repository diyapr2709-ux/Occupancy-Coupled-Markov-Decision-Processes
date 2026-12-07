"""The quarterly decision the agents share: one first-line drug for every patient of a quarter.

ocmdp.agents.oc_sac.train runs the same loop inline; the comparators of other algorithm
families (ocmdp.agents.dqn, ocmdp.agents.ppo) step through it here, so every agent sees
the same quarter-level transitions: the drug is given to each patient through the
constraint filter, the reward is reward_scale times the quarter's mean per-patient
reward, and the transition ends when the quarter closes or the episode does. Training
episodes start from the seeds oc_sac.train uses, so the reset sequence is shared.
"""

import numpy as np

from ocmdp.agents.oc_sac import TRAIN_SEED_BASE
from ocmdp.components.constraint_filter import sample_feasible


def training_reset_seed(seed: int, episode: int) -> int:
    """The reset seed of training episode `episode` of training seed `seed`, as oc_sac.train draws it."""
    return TRAIN_SEED_BASE + seed * 100_000 + episode


def play_quarter(env, drug: int, info: dict, rng: np.random.Generator) -> tuple[np.ndarray, float, bool, dict, float, int]:
    """Give `drug` to every patient of the current quarter; returns (obs, mean reward, done, info, failure sum, patients).

    The failure sum is the expected failure of the drugs actually given, the quantity
    oc_sac.train's learning curve averages per episode.
    """
    one_hot = np.eye(env.action_space.n)[drug]
    quarter, reward_sum, failure_sum, n, done = info["quarter"], 0.0, 0.0, 0, False
    while info["quarter"] == quarter and not done:
        action = sample_feasible(one_hot, info["action_mask"], rng)
        failure_sum += info["fail_prob"][action]
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum, n, done = reward_sum + reward, n + 1, terminated or truncated
    return obs, reward_sum / n, done, info, failure_sum, n

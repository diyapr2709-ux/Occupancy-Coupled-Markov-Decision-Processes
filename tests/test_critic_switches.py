"""The stage-2 switches of the noise-gap diagnosis (ocmdp.agents.oc_sac): the pieces of the SAC update that differ from
double DQN, each off by default and leaving the default update unchanged."""

import pytest
import torch

from ocmdp.agents.oc_sac import SACConfig, parameter_sha256, train
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation

TINY = dict(total_quarters=240, learning_starts=48, batch_size=32, hidden_dim=16, dual_update_every=40, temperature="fixed", alpha=0.1)
SWITCHES = [{"critic_loss": "huber"}, {"target_copy_every": 40}, {"critic_target": "double_q"}, {"critics": "single"}, {"actor_updates": 2}]


def tiny_env():
    cfg = ToyConfig.paired(horizon_quarters=6, decisions_per_quarter=3, expected_reward=True, markov_observation=True, resistance_noise=0.2)
    return MechanismObservation(ToyOCMDPEnv(cfg))


@pytest.mark.parametrize("bad", [{"critic_loss": "l1"}, {"critic_target": "max"}, {"critics": "triple"}, {"target_copy_every": -1},
                                 {"actor_updates": 0}, {"actor_updates": True}, {"critic_target": "double_q", "n_step": 3}])  # fmt: skip
def test_config_rejects_bad_switch_settings(bad):
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, **bad})


@pytest.mark.parametrize("switch", SWITCHES)
def test_each_switch_keeps_the_initial_weights_and_changes_the_learned_ones(switch):
    default, switched = train(tiny_env(), SACConfig(**TINY), 0), train(tiny_env(), SACConfig(**TINY, **switch), 0)
    assert default.parameter_sha256["initial"] == switched.parameter_sha256["initial"]
    assert parameter_sha256(default.agent) != parameter_sha256(switched.agent)


def test_hard_target_copies_leave_the_targets_equal_to_the_online_critics_at_a_copy():
    agent = train(tiny_env(), SACConfig(**TINY, target_copy_every=40), 0).agent  # 240 decisions: the last update is followed by a copy
    for target, online in ((agent.q1_target, agent.q1), (agent.q2_target, agent.q2), (agent.reserve_target, agent.reserve)):
        for a, b in zip(target.parameters(), online.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_a_single_critic_serves_targets_and_actor_and_the_second_is_never_trained():
    torch.manual_seed(0)
    result = train(tiny_env(), SACConfig(**TINY, critics="single"), 0)
    agent = result.agent
    obs = torch.rand(4, agent.obs_dim)
    torch.testing.assert_close(agent.q(obs), agent.q1(obs, agent.embeddings)[0])
    fresh = train(tiny_env(), SACConfig(**{**TINY, "total_quarters": 49}, critics="single"), 0).agent  # one update only
    initial = train(tiny_env(), SACConfig(**{**TINY, "total_quarters": 49}), 0).agent
    for a, b in zip(fresh.q2.parameters(), agent.q2.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)  # q2 never moves under the single critic
    assert any(not torch.equal(a, b) for a, b in zip(initial.q2.parameters(), agent.q2.parameters()))


def test_the_exploration_floor_draws_a_uniform_drug_with_its_probability_and_is_the_policy_otherwise():
    import numpy as np

    from ocmdp.agents.oc_sac import Agent, behaviour

    equal = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    torch.manual_seed(0)
    agent = Agent(9, equal, equal / 2, 2, SACConfig(**TINY), 0.8)
    assert behaviour(agent, 4) == agent.choose  # the default draws the random stream exactly as before
    with pytest.raises(ValueError):
        SACConfig(**TINY, explore_epsilon=1.5)
    torch.manual_seed(0)
    always = Agent(9, equal, equal / 2, 2, SACConfig(**TINY, explore_epsilon=1.0), 0.8)
    obs = np.zeros(9, dtype=np.float32)
    picks = [behaviour(always, 4)(obs, np.random.default_rng(s)) for s in range(400)]
    assert sorted(set(picks)) == [0, 1, 2, 3] and max(np.bincount(picks)) < 140  # uniform over the four drugs


def test_the_exploration_floor_keeps_the_initial_weights_and_changes_training():
    default, explored = train(tiny_env(), SACConfig(**TINY), 0), train(tiny_env(), SACConfig(**TINY, explore_epsilon=0.1), 0)
    assert default.parameter_sha256["initial"] == explored.parameter_sha256["initial"]
    assert parameter_sha256(default.agent) != parameter_sha256(explored.agent)

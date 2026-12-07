"""Shared machinery options of ocmdp.agents.oc_sac added on 2026-12-06: n-step soft targets, critic LayerNorm and the
state-entropy reward of the comparator of arXiv 2506.07085. Each is off by default and leaves the default path unchanged."""

import io

import numpy as np
import pytest
import torch

from ocmdp.agents.oc_sac import (Agent, SACConfig, _n_step_target, _Replay, checkpoint_bytes, load_checkpoint, occupancy_feature_index,
                                 parameter_sha256, train)  # fmt: skip
from ocmdp.components.pairwise import PairwiseScorer
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation
from ocmdp.objectives.state_entropy import knn_log_distance

TINY = dict(total_quarters=240, learning_starts=48, batch_size=32, hidden_dim=16, dual_update_every=40, temperature="fixed", alpha=0.1)
EXACT_C = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])


def tiny_env(delay: int = 1, condition_map=None):
    cfg = ToyConfig.paired(horizon_quarters=6, decisions_per_quarter=3, expected_reward=True, markov_observation=True, delay=delay)
    toy = ToyOCMDPEnv(cfg)
    return MechanismObservation(toy) if condition_map is None else MechanismObservation(toy, mechanism_map=condition_map)


@pytest.mark.parametrize("bad", [{"n_step": 0}, {"n_step": 2.0}, {"n_step": True}, {"critic_norm": "batch"}, {"state_entropy": -0.1},
                                 {"state_entropy_k": 0}, {"state_entropy_k": 32}, {"state_entropy": 0.1, "n_step": 3}])  # fmt: skip
def test_config_rejects_bad_machinery_settings(bad):
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, **bad})


def test_defaults_are_off_and_a_default_checkpoint_records_none_of_the_new_fields():
    cfg = SACConfig()
    assert (cfg.n_step, cfg.critic_norm, cfg.state_entropy) == (1, "none", 0.0)
    result = train(tiny_env(), SACConfig(**TINY), 0)
    data = torch.load(io.BytesIO(checkpoint_bytes(result.agent, 240)), weights_only=True)
    assert not {"n_step", "critic_norm", "state_entropy", "state_entropy_k"} & set(data["config"])


# --- n-step soft targets -----------------------------------------------------------------------------------------------------------


def _replay_with(rewards, dones, capacity=None):
    n = len(rewards)
    replay = _Replay(capacity or n, 2, 2)
    for i, (r, d) in enumerate(zip(rewards, dones)):
        replay.add([i, 0], [0, 0], 0, r, 0.0, [i + 1, 0], [0, 0], d)
    return replay


class _FixedRng:
    """Stands in for the sampling generator so a test chooses which transitions are drawn."""

    def __init__(self, idx):
        self.idx = np.asarray(idx)

    def integers(self, high, size):
        assert size == len(self.idx) and self.idx.max() < high
        return self.idx


def test_the_sampled_successors_stop_at_an_episode_end_and_at_the_newest_transition():
    replay = _replay_with([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0, 0, 1, 0, 0, 0])
    batch = replay.sample(4, _FixedRng([0, 1, 3, 5]), horizon=3)
    np.testing.assert_array_equal(batch["seq_included"].numpy(), [[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]])
    np.testing.assert_array_equal(batch["seq_reward"][:, 0].numpy(), [1, 2, 4, 6])
    np.testing.assert_array_equal(batch["last_next_obs"][:, 0].numpy(), [3, 3, 6, 6])  # bootstrap from the last summed transition
    np.testing.assert_array_equal(batch["last_done"].numpy(), [1, 1, 0, 0])


def test_the_successors_follow_a_wrapped_buffer_in_insertion_order():
    replay = _replay_with([1.0, 2.0, 3.0, 4.0, 5.0], [0, 0, 0, 0, 0], capacity=4)  # the fifth add overwrites position 0
    batch = replay.sample(3, _FixedRng([3, 1, 0]), horizon=3)
    # position 3 holds the fourth transition, followed by the fifth at position 0; position 0 is the newest, with nothing after it
    np.testing.assert_array_equal(batch["seq_included"].numpy(), [[1, 1, 0], [1, 1, 1], [1, 0, 0]])
    np.testing.assert_array_equal(batch["seq_reward"][0, :2].numpy(), [4, 5])


def test_sampling_draws_the_same_transitions_whatever_the_horizon():
    replay = _replay_with(list(map(float, range(50))), [0] * 50)
    one = replay.sample(16, np.random.default_rng(3))
    three = replay.sample(16, np.random.default_rng(3), horizon=3)
    for key in one:
        torch.testing.assert_close(one[key], three[key], rtol=0, atol=0)


def _agent(**cfg):
    torch.manual_seed(0)
    return Agent(9, EXACT_C, EXACT_C, 2, SACConfig(**{**TINY, **cfg}), 0.8)


def test_the_n_step_target_is_the_discounted_soft_return_written_out():
    agent = _agent(n_step=3)
    gen = torch.Generator().manual_seed(1)
    obs = torch.rand(5, 3, 9, generator=gen)  # s_0, s_1, s_2 per sample; s_3 is the bootstrap state
    last = torch.rand(5, 9, generator=gen)
    rewards = -torch.rand(5, 3, generator=gen)
    included = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.float32)
    done = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    batch = {"seq_included": included, "seq_reward": rewards, "seq_obs": obs[:, 1:], "seq_base": torch.zeros(5, 2, 4),
             "last_next_obs": last, "last_next_base": torch.zeros(5, 4), "last_done": done}  # fmt: skip
    alpha, gamma = torch.tensor(0.1), agent.cfg.gamma
    with torch.no_grad():
        got = _n_step_target(agent, batch, alpha)
        for b in range(5):
            m = int(included[b].sum())
            expected = rewards[b, 0].item()
            for k in range(1, m):
                h = agent.entropy(agent.policy(obs[b, k][None]))[0].item()
                expected += gamma**k * (alpha.item() * h + rewards[b, k].item())
            p = agent.policy(last[b][None])
            v = ((p * agent.q(last[b][None], target=True)).sum(-1) + alpha * agent.entropy(p))[0].item()
            expected += gamma**m * (1 - done[b].item()) * v
            assert got[b].item() == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_a_one_step_prefix_gives_the_one_step_target():
    agent = _agent(n_step=2)
    gen = torch.Generator().manual_seed(2)
    next_obs, reward = torch.rand(4, 9, generator=gen), -torch.rand(4, generator=gen)
    batch = {"seq_included": torch.tensor([[1.0, 0.0]] * 4), "seq_reward": torch.stack([reward, torch.zeros(4)], 1),
             "seq_obs": torch.rand(4, 1, 9, generator=gen), "seq_base": torch.zeros(4, 1, 4), "last_next_obs": next_obs,
             "last_next_base": torch.zeros(4, 4), "last_done": torch.zeros(4)}  # fmt: skip
    with torch.no_grad():
        p = agent.policy(next_obs)
        one_step = reward + agent.cfg.gamma * ((p * agent.q(next_obs, target=True)).sum(-1) + 0.1 * agent.entropy(p))
        torch.testing.assert_close(_n_step_target(agent, batch, torch.tensor(0.1)), one_step)


def test_n_step_training_keeps_the_initial_weights_and_changes_the_learned_ones():
    default, nstep = train(tiny_env(), SACConfig(**TINY), 0), train(tiny_env(), SACConfig(**TINY, n_step=3), 0)
    assert default.parameter_sha256["initial"] == nstep.parameter_sha256["initial"]
    assert parameter_sha256(default.agent) != parameter_sha256(nstep.agent)


# --- critic LayerNorm --------------------------------------------------------------------------------------------------------------


def test_layer_norm_sits_between_each_hidden_linear_layer_and_its_relu_and_leaves_the_linear_initialisation_unchanged():
    torch.manual_seed(5)
    plain = PairwiseScorer(7, 2, 16)
    torch.manual_seed(5)
    normed = PairwiseScorer(7, 2, 16, layer_norm=True)
    kinds = [type(m).__name__ for m in normed.state_encoder] + [type(m).__name__ for m in normed.pair_head]
    assert kinds == ["Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear"]
    plain_linear = [m for m in [*plain.state_encoder, *plain.pair_head] if isinstance(m, torch.nn.Linear)]
    normed_linear = [m for m in [*normed.state_encoder, *normed.pair_head] if isinstance(m, torch.nn.Linear)]
    for a, b in zip(plain_linear, normed_linear, strict=True):
        torch.testing.assert_close(a.weight, b.weight, rtol=0, atol=0)


def test_layer_norm_goes_into_every_critic_and_not_the_actor_and_survives_a_checkpoint():
    result = train(tiny_env(), SACConfig(**TINY, critic_norm="layer"), 0)
    agent = result.agent
    for critic in (agent.q1, agent.q2, agent.q1_target, agent.q2_target, agent.reserve.scorer, agent.reserve_target.scorer):
        assert any(isinstance(m, torch.nn.LayerNorm) for m in critic.modules())
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in agent.actor.modules())
    loaded, _ = load_checkpoint(checkpoint_bytes(agent, 240))
    assert loaded.cfg.critic_norm == "layer" and parameter_sha256(loaded) == parameter_sha256(agent)


# --- state-entropy reward ----------------------------------------------------------------------------------------------------------


def test_knn_log_distance_reads_the_kth_nearest_other_point():
    points = torch.tensor([[0.0], [1.0], [3.0], [7.0]])
    torch.testing.assert_close(knn_log_distance(points, 1), torch.log1p(torch.tensor([1.0, 1.0, 2.0, 4.0])))
    torch.testing.assert_close(knn_log_distance(points, 2), torch.log1p(torch.tensor([3.0, 2.0, 3.0, 6.0])))
    assert knn_log_distance(torch.zeros(3, 2), 1).abs().max() == 0  # coincident states earn nothing
    with pytest.raises(ValueError):
        knn_log_distance(points, 4)


@pytest.mark.parametrize("delay", [0, 1, 2])
@pytest.mark.parametrize("no_c", [False, True])
def test_the_occupancy_features_are_the_visible_and_pending_occupancy_blocks(delay, no_c):
    env = tiny_env(delay, np.eye(4) if no_c else None)
    toy = env.unwrapped
    width = env.mechanism_map.shape[1]
    index = occupancy_feature_index(env.observation_space.shape[0], toy.coupling.n_mechanisms, width).numpy()
    obs, info = env.reset(seed=0)
    for drug in (0, 2, 3):  # three quarters, a different drug in each, so the visible and pending blocks differ
        quarter = info["quarter"]
        while info["quarter"] == quarter:
            obs, _, _, _, info = env.step(drug)
    pending = np.zeros((delay, 4))
    if delay:
        recorded = toy.occupancy.pending
        pending[delay - len(recorded) :] = recorded
    expected = np.clip(np.concatenate([toy.occupancy.value @ env.mechanism_map, (pending @ env.mechanism_map).ravel()]), 0, 1)
    np.testing.assert_allclose(obs[index], expected, rtol=0, atol=1e-6)


def test_the_state_entropy_reward_is_built_only_when_asked_for_and_changes_training():
    default, state = train(tiny_env(), SACConfig(**TINY, entropy="action"), 0), train(tiny_env(), SACConfig(**TINY, entropy="action", state_entropy=0.1), 0)
    assert default.agent.occupancy_features is None and state.agent.occupancy_features is not None
    assert default.parameter_sha256["initial"] == state.parameter_sha256["initial"]
    assert parameter_sha256(default.agent) != parameter_sha256(state.agent)
    with pytest.raises(ValueError):
        occupancy_feature_index(10, 2, 4)


# --- tree-backup correction --------------------------------------------------------------------------------------------------------


def _tb_batch(seed=3):
    gen = torch.Generator().manual_seed(seed)
    included = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.float32)
    return {"seq_included": included, "seq_reward": -torch.rand(4, 3, generator=gen), "seq_obs": torch.rand(4, 2, 9, generator=gen),
            "seq_base": torch.zeros(4, 2, 4), "seq_action": torch.randint(0, 4, (4, 2), generator=gen),
            "last_next_obs": torch.rand(4, 9, generator=gen), "last_next_base": torch.zeros(4, 4), "last_done": torch.tensor([0.0, 1.0, 0.0, 0.0])}  # fmt: skip


def _one_hot_policy(agent, pick):
    """Replace the agent's policy by a point mass chosen per observation, so the recorded drug's probability is 0 or 1."""
    agent.policy = lambda obs: torch.nn.functional.one_hot(pick(obs), 4).to(obs.dtype)


def test_tree_backup_is_the_uncorrected_target_when_the_policy_takes_the_recorded_drugs():
    from ocmdp.agents.oc_sac import _tree_backup_target

    agent = _agent(n_step=3, n_step_correction="tree_backup")
    batch = _tb_batch()
    recorded = {tuple(batch["seq_obs"][b, k].tolist()): int(batch["seq_action"][b, k]) for b in range(4) for k in range(2)}
    _one_hot_policy(agent, lambda obs: torch.tensor([recorded.get(tuple(o.tolist()), 0) for o in obs]))
    with torch.no_grad():
        torch.testing.assert_close(_tree_backup_target(agent, batch, torch.tensor(0.1)), _n_step_target(agent, batch, torch.tensor(0.1)))


def test_tree_backup_is_the_one_step_target_at_the_next_state_when_the_policy_never_takes_the_recorded_drugs():
    from ocmdp.agents.oc_sac import _tree_backup_target

    agent = _agent(n_step=3, n_step_correction="tree_backup")
    batch = _tb_batch()
    batch["seq_action"] = torch.full((4, 2), 3)
    _one_hot_policy(agent, lambda obs: torch.zeros(len(obs), dtype=torch.long))  # always drug 0, never the recorded drug 3
    with torch.no_grad():
        got = _tree_backup_target(agent, batch, torch.tensor(0.1))
        for b in range(4):
            if batch["seq_included"][b, 1] > 0:  # one step, then the expected value at s_1 under the policy
                s1 = batch["seq_obs"][b, 0][None]
                expected = batch["seq_reward"][b, 0] + agent.cfg.gamma * agent.q(s1, target=True)[0, 0]
            else:
                last = batch["last_next_obs"][b][None]
                expected = batch["seq_reward"][b, 0] + agent.cfg.gamma * (1 - batch["last_done"][b]) * agent.q(last, target=True)[0, 0]
            assert got[b].item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)


def test_tree_backup_training_runs_and_is_checked():
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, "n_step_correction": "retrace"})
    default, corrected = train(tiny_env(), SACConfig(**TINY, n_step=3), 0), train(tiny_env(), SACConfig(**TINY, n_step=3, n_step_correction="tree_backup"), 0)
    assert default.parameter_sha256["initial"] == corrected.parameter_sha256["initial"]
    assert parameter_sha256(default.agent) != parameter_sha256(corrected.agent)


def test_on_equal_classes_without_the_critic_entropy_the_two_updates_agree_to_rounding():
    """The ZB0 premise: with critic_entropy 0 and equal classes the critic step is bitwise the same for both agents and the
    actor's gradients agree to rounding. (Adam's first step is about lr times the gradient's sign, so rounding in tiny
    gradient entries can still move the parameters apart; the runs agree in distribution, not seed by seed.)"""
    from ocmdp.agents.lagrangian import DualVariable
    from ocmdp.agents.losses import actor_loss
    from ocmdp.agents.oc_sac import _update

    equal = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])  # two classes of two drugs
    agents = {}
    for space in ("pushforward", "action"):
        torch.manual_seed(7)
        agents[space] = Agent(9, equal, equal / equal.sum(1, keepdim=True), 2, SACConfig(**{**TINY, "alpha": 0.3, "critic_entropy": 0.0, "entropy": space}), 0.8)
    gen = torch.Generator().manual_seed(8)
    batch = {"obs": torch.rand(32, 9, generator=gen), "next_obs": torch.rand(32, 9, generator=gen), "base": torch.zeros(32, 4),
             "next_base": torch.zeros(32, 4), "action": torch.randint(0, 4, (32,), generator=gen), "reward": -torch.rand(32, generator=gen),
             "cost": torch.zeros(32), "done": torch.zeros(32)}  # fmt: skip
    grads = {}
    for space, agent in agents.items():
        probs = agent.policy(batch["obs"])
        with torch.no_grad():
            q, reserve = agent.q(batch["obs"]), agent.reserve(batch["obs"], agent.embeddings)
        agent.actor.zero_grad()
        actor_loss(probs, q, reserve, torch.full((32,), 0.3), 0.0, agent.entropy(probs)).backward()
        grads[space] = {n: p.grad.clone() for n, p in agent.actor.named_parameters()}
        critic_opt = torch.optim.Adam([*agent.q1.parameters(), *agent.q2.parameters(), *agent.reserve.parameters()], lr=1e-3)
        _update(agent, torch.optim.Adam(agent.actor.parameters(), lr=3e-4), critic_opt, None, DualVariable(0.05, 0.5, update_every=40), batch)
    for name in grads["pushforward"]:
        torch.testing.assert_close(grads["pushforward"][name], grads["action"][name], rtol=0, atol=1e-6, msg=name)
    for critic in ("q1", "q2", "reserve"):
        for a, b in zip(getattr(agents["pushforward"], critic).parameters(), getattr(agents["action"], critic).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


# --- hard class map for measured instances -------------------------------------------------------------------------------------------


def test_the_hard_class_map_removes_the_broad_spectrum_credit_and_is_checked():
    from ocmdp.agents.oc_sac import hard_class_map
    from ocmdp.objectives.pushforward_entropy import pushforward_entropy

    row_normalised = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])  # the middle drug's row spreads over both mechanisms
    hard = torch.tensor(hard_class_map("2,1", 3), dtype=torch.float32)
    point = torch.tensor([[0.0, 1.0, 0.0]])
    assert pushforward_entropy(point, row_normalised).item() > 0.69  # log 2 for one drug: the defect
    assert pushforward_entropy(point, hard).item() == 0.0  # one drug is one class
    np.testing.assert_array_equal(hard_class_map("1,3,1", 5), np.repeat(np.eye(3), [1, 3, 1], axis=0))
    with pytest.raises(ValueError):
        hard_class_map("2,2", 5)
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, "class_map": "2,x"})


def test_training_with_a_hard_class_map_uses_it_and_round_trips():
    result = train(tiny_env(), SACConfig(**TINY, class_map="3,1"), 0)  # the tiny env's two classes of two, relabelled 3 + 1
    np.testing.assert_array_equal(result.agent.assignment.numpy(), np.repeat(np.eye(2), [3, 1], axis=0))
    loaded, _ = load_checkpoint(checkpoint_bytes(result.agent, 240))
    assert loaded.cfg.class_map == "3,1" and parameter_sha256(loaded) == parameter_sha256(result.agent)

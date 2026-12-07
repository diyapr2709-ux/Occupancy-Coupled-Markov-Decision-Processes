"""The entropy forms added on 2026-12-05: the similarity space and the occupancy form (ocmdp.agents.oc_sac)."""

import io
import math

import numpy as np
import pytest
import torch

from ocmdp.agents.oc_sac import Agent, SACConfig, checkpoint_bytes, load_checkpoint, projected_occupancy_base, train
from ocmdp.core.occupancy import OccupancyMeasure
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation
from ocmdp.objectives.pushforward_entropy import categorical_entropy, pushforward_entropy

TINY = dict(total_quarters=240, learning_starts=48, batch_size=32, hidden_dim=16, dual_update_every=40)
EXACT_C = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # classes of sizes 3 and 1


def tiny_env(**kwargs):
    cfg = ToyConfig.paired(horizon_quarters=6, decisions_per_quarter=3, expected_reward=True, markov_observation=True, **kwargs)
    return MechanismObservation(ToyOCMDPEnv(cfg))


def agent_for(embeddings: torch.Tensor, lam: float | None = None, **cfg) -> Agent:
    assignment = embeddings / embeddings.sum(1, keepdim=True)
    return Agent(5, embeddings, assignment, embeddings.shape[1], SACConfig(**{**TINY, **cfg}), lam)


@pytest.mark.parametrize("bad", [{"entropy": "shannon"}, {"entropy_of": "trajectory"}, {"similarity_bandwidth": 0.0}])
def test_config_rejects_unknown_forms(bad):
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, **bad})


def test_similarity_form_equals_the_pushforward_form_on_exact_classes():
    similarity, pushforward = agent_for(EXACT_C, entropy="similarity"), agent_for(EXACT_C, entropy="pushforward")
    probs = torch.softmax(torch.randn(64, 4, generator=torch.Generator().manual_seed(0)), -1)
    torch.testing.assert_close(similarity.entropy(probs), pushforward.entropy(probs), atol=1e-6, rtol=0)
    assert (similarity.entropy_floor, similarity.entropy_max) == pytest.approx((pushforward.entropy_floor, pushforward.entropy_max), abs=1e-4)


def test_similarity_form_lies_between_pushforward_and_action_entropy_when_classes_are_only_approximate():
    nearly = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.8, 0.05], [0.0, 1.0]])
    agent = agent_for(nearly, entropy="similarity", similarity_bandwidth=0.1)
    probs = torch.tensor([[0.3, 0.3, 0.3, 0.1]])
    merged = pushforward_entropy(probs, EXACT_C / EXACT_C.sum(1, keepdim=True))  # the three near-identical drugs counted once
    h = agent.entropy(probs)
    assert merged.item() < h.item() < categorical_entropy(probs).item()
    probs.requires_grad_(True)
    agent.entropy(probs).sum().backward()
    assert torch.isfinite(probs.grad).all()


def test_projected_occupancy_base_is_the_occupancy_once_this_quarter_has_entered():
    rng = np.random.default_rng(0)
    for delay, closes_before in ((1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (0, 0)):
        occupancy = OccupancyMeasure(3, lam=0.8, delay=delay)
        for _ in range(closes_before):
            occupancy.update(rng.dirichlet(np.ones(3)))
        base = projected_occupancy_base(occupancy.value, occupancy.pending, 0.8)
        assert base.sum() == pytest.approx(0.8)
        this_quarter = rng.dirichlet(np.ones(3))
        occupancy.update(this_quarter)
        for _ in range(delay):  # arbitrary later quarters do not touch what this quarter contributes
            occupancy.update(rng.dirichlet(np.ones(3)))
        assert np.allclose(occupancy.value, base + 0.2 * this_quarter)


def test_occupancy_form_pays_a_deterministic_rotation_and_the_policy_form_does_not():
    policy_form, occupancy_form = agent_for(EXACT_C, entropy_of="policy"), agent_for(EXACT_C, 0.8, entropy_of="occupancy")
    one_hot = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    spread_base = 0.8 * torch.tensor([[1.0 / 6, 1.0 / 6, 1.0 / 6, 0.5]])  # pressure so far split evenly over the two mechanisms
    assert policy_form.entropy(one_hot).item() == pytest.approx(0.0, abs=1e-6)
    assert occupancy_form.entropy(one_hot, spread_base).item() > 0.5
    concentrated_base = 0.8 * one_hot
    assert occupancy_form.entropy(one_hot, concentrated_base).item() == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        occupancy_form.entropy(one_hot)
    with pytest.raises(ValueError):
        agent_for(EXACT_C, None, entropy_of="occupancy")


def test_occupancy_form_trains_deterministically_and_round_trips_through_a_checkpoint():
    cfg = SACConfig(**TINY, entropy_of="occupancy")
    a, b = train(tiny_env(), cfg, seed=1), train(tiny_env(), cfg, seed=1)
    assert a.episode_failure == b.episode_failure and all(math.isfinite(x) for x in a.entropy)
    assert a.agent.occupancy_memory == tiny_env().unwrapped.config.lam
    loaded, decisions = load_checkpoint(checkpoint_bytes(a.agent, 240))
    assert decisions == 240 and loaded.cfg.entropy_of == "occupancy" and loaded.occupancy_memory == a.agent.occupancy_memory
    for p, q in zip(loaded.parameters(), a.agent.parameters()):
        torch.testing.assert_close(p, q)


def test_both_entropy_spaces_share_the_occupancy_form_code_path():
    """The action-space agent under the occupancy form differs from the pushforward one only in its assignment."""
    push = train(tiny_env(), SACConfig(**TINY, entropy_of="occupancy"), seed=0).agent
    action = train(tiny_env(), SACConfig(**TINY, entropy_of="occupancy", entropy="action"), seed=0).agent
    base = 0.8 * torch.full((1, 4), 0.25)
    probs = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    assert push.entropy(probs, base).item() == pytest.approx(categorical_entropy((base + 0.2 * probs) @ push.assignment).item())
    assert action.entropy(probs, base).item() == pytest.approx(categorical_entropy(base + 0.2 * probs).item())


def test_the_policy_form_is_unchanged_by_the_new_fields():
    """The state dict has no new entries, and a default-path checkpoint (the format written before the fields existed) loads."""
    agent = agent_for(EXACT_C)
    assert "similarity" not in agent.state_dict() and agent.occupancy_memory is None
    loaded, _ = load_checkpoint(checkpoint_bytes(agent, 10))
    assert loaded.cfg == agent.cfg and loaded.cfg.entropy_of == "policy" and loaded.cfg.actor == "drug" and loaded.occupancy_memory is None


# --- the comparators adopted on 2026-12-05: hybrid entropy, the class-level actor, uniform over mechanisms --------------------


@pytest.mark.parametrize("bad", [{"hybrid_within_ratio": 1.5}, {"actor": "mechanism"}])
def test_config_rejects_unknown_comparator_settings(bad):
    with pytest.raises(ValueError):
        SACConfig(**{**TINY, **bad})


def test_hybrid_entropy_interpolates_between_the_pushforward_and_action_forms():
    probs = torch.softmax(torch.randn(32, 4, generator=torch.Generator().manual_seed(1)), -1)
    push, action = agent_for(EXACT_C, entropy="pushforward").entropy(probs), agent_for(EXACT_C, entropy="action").entropy(probs)
    torch.testing.assert_close(agent_for(EXACT_C, entropy="hybrid", hybrid_within_ratio=0.0).entropy(probs), push)
    torch.testing.assert_close(agent_for(EXACT_C, entropy="hybrid", hybrid_within_ratio=1.0).entropy(probs), action)
    torch.testing.assert_close(agent_for(EXACT_C, entropy="hybrid", hybrid_within_ratio=0.5).entropy(probs), 0.5 * (push + action))
    half = agent_for(EXACT_C, entropy="hybrid", hybrid_within_ratio=0.5)
    assert half.entropy_floor < half.entropy_target < half.entropy_max


def test_class_actor_is_uniform_inside_each_class_and_reaches_the_same_entropy_range():
    torch.manual_seed(0)
    by_class, by_drug = agent_for(EXACT_C, actor="class"), agent_for(EXACT_C, actor="drug")
    obs = torch.rand(16, 5)
    probs = by_class.policy(obs)
    torch.testing.assert_close(probs.sum(-1), torch.ones(16))
    torch.testing.assert_close(probs[:, 0], probs[:, 1])
    torch.testing.assert_close(probs[:, 1], probs[:, 2])
    assert by_class.class_to_drug.shape == (2, 4) and by_class.class_embeddings.shape == (2, 2)
    assert (by_class.entropy_floor, by_class.entropy_max) == pytest.approx((by_drug.entropy_floor, by_drug.entropy_max), abs=1e-4)
    assert "class_to_drug" not in by_class.state_dict()
    # the drug-level actor with tied embeddings is uniform inside each class as well: the two differ by a reparametrisation only
    drug_probs = by_drug.policy(obs)
    torch.testing.assert_close(drug_probs[:, 0], drug_probs[:, 1])


def test_class_actor_trains_and_round_trips_through_a_checkpoint():
    result = train(tiny_env(), SACConfig(**TINY, actor="class"), seed=2)
    assert all(math.isfinite(x) for x in result.episode_failure)
    loaded, _ = load_checkpoint(checkpoint_bytes(result.agent, 240))
    assert loaded.cfg.actor == "class"
    obs = torch.rand(3, tiny_env().observation_space.shape[0])
    torch.testing.assert_close(loaded.policy(obs), result.agent.policy(obs))


def test_uniform_over_mechanisms_splits_mass_by_class_then_by_drug():
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "experiments"))
    try:
        from reference_policies import uniform_over_mechanisms
    finally:
        sys.path.remove(str(root / "experiments"))
    policy = uniform_over_mechanisms([(0, 1, 2), (3,)], 4)
    assert policy.name == "uniform-over-mechanisms"
    assert np.allclose(policy.probs(None, {}), [1 / 6, 1 / 6, 1 / 6, 1 / 2])
    with pytest.raises(ValueError):
        uniform_over_mechanisms([(0, 1), (3,)], 4)


def test_a_default_path_checkpoint_carries_none_of_the_later_fields():
    """An agent on the original code path is saved as before the fields existed: the bit-identity check with commit c6cd08c holds."""
    trained = train(tiny_env(), SACConfig(**TINY), seed=0).agent  # train() hands every agent the environment's lam
    for agent in (agent_for(EXACT_C), trained):
        data = torch.load(io.BytesIO(checkpoint_bytes(agent, 10)), weights_only=True)
        assert "occupancy_memory" not in data and not set(data["config"]) & {"entropy_of", "similarity_bandwidth", "hybrid_within_ratio", "actor"}
    shifted = torch.load(io.BytesIO(checkpoint_bytes(agent_for(EXACT_C, 0.8, entropy_of="occupancy", actor="class"), 10)), weights_only=True)
    assert shifted["occupancy_memory"] == 0.8 and shifted["config"]["entropy_of"] == "occupancy" and shifted["config"]["actor"] == "class"
    assert "similarity_bandwidth" not in shifted["config"]

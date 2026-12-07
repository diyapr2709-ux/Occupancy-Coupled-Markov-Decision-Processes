"""The comparators of other algorithm families (ocmdp.agents.dqn, ocmdp.agents.ppo), the quarterly step they share
(ocmdp.agents.quarters), and experiments/train_comparators.py driving several comparators in one launch."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from ocmdp.agents import dqn, ppo
from ocmdp.agents.oc_sac import parameter_sha256
from ocmdp.agents.quarters import play_quarter, training_reset_seed
from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation

ROOT = Path(__file__).resolve().parents[1]
DQN_TINY = dict(total_quarters=300, batch_size=16, hidden_dim=16, target_update_interval=20)
PPO_TINY = dict(total_quarters=300, n_envs=4, n_steps=12, batch_size=24, n_epochs=3, hidden_dim=16)


def tiny_env():
    cfg = ToyConfig.paired(horizon_quarters=6, decisions_per_quarter=3, expected_reward=True, markov_observation=True)
    return MechanismObservation(ToyOCMDPEnv(cfg))


# --- the quarterly step ------------------------------------------------------------------------------------------------------------


def test_play_quarter_gives_the_drug_to_every_patient_of_the_quarter_and_returns_their_mean_reward():
    env, manual = tiny_env(), tiny_env()
    _, info = env.reset(seed=3)
    manual.reset(seed=3)
    obs, reward, done, info, failures, n = play_quarter(env, 2, info, np.random.default_rng(0))
    rewards = [manual.step(2)[1] for _ in range(3)]
    assert n == 3 and not done and info["quarter"] == 1
    assert reward == pytest.approx(np.mean(rewards)) and failures == pytest.approx(-sum(rewards))  # expected reward is -P(fail)
    assert training_reset_seed(2, 5) == 1_000_000 + 200_005


# --- DQN, Double DQN, Munchausen DQN -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [{"target": "rainbow"}, {"learning_starts": 300}, {"exploration_final_eps": 1.5}, {"munchausen_clip": 0.0},
                                 {"drug_embedding": "learned"}])  # fmt: skip
def test_dqn_config_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        dqn.DQNConfig(**{**DQN_TINY, **bad})


def test_the_exploration_schedule_is_the_librarys_linear_one():
    cfg = dqn.DQNConfig(total_quarters=10_000)
    assert cfg.epsilon(0) == 1.0 and cfg.epsilon(600) == pytest.approx(0.55) and cfg.epsilon(1200) == pytest.approx(0.1)
    assert cfg.epsilon(9000) == pytest.approx(0.1)


def _batch(n=6, obs_dim=9, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return {"obs": torch.rand(n, obs_dim, generator=gen), "next_obs": torch.rand(n, obs_dim, generator=gen),
            "reward": -torch.rand(n, generator=gen), "done": torch.tensor([0.0, 1.0] * (n // 2)), "action": torch.arange(n) % 4}  # fmt: skip


@pytest.mark.parametrize("target", dqn.TARGETS)
def test_each_target_is_its_published_formula(target):
    torch.manual_seed(0)
    agent = dqn.DQNAgent(9, torch.rand(4, 2), dqn.DQNConfig(**DQN_TINY, target=target))
    with torch.no_grad():
        for p in agent.q.parameters():  # online and target networks differ, so double DQN is not plain DQN here
            p.add_(0.1 * torch.randn_like(p))
    batch, gamma, tau = _batch(), agent.cfg.gamma, agent.cfg.munchausen_tau
    with torch.no_grad():
        nxt, online = agent.values(batch["next_obs"], target=True), agent.values(batch["next_obs"])
        if target == "dqn":
            value = nxt.max(-1).values
            bonus = 0.0
        elif target == "double":
            value = nxt[torch.arange(6), online.argmax(-1)]
            bonus = 0.0
        else:
            pi = torch.softmax(nxt / tau, -1)
            value = (pi * (nxt - tau * torch.log(pi))).sum(-1)
            log_pi = F.log_softmax(agent.values(batch["obs"], target=True) / tau, -1)[torch.arange(6), batch["action"]]
            bonus = agent.cfg.munchausen_alpha * (tau * log_pi).clamp(-1.0, 0.0)
        expected = batch["reward"] + bonus + gamma * (1 - batch["done"]) * value
    torch.testing.assert_close(dqn.td_target(agent, batch), expected, rtol=1e-5, atol=1e-5)


def test_munchausen_without_its_bonus_tends_to_dqn_as_tau_falls():
    torch.manual_seed(0)
    embeddings = torch.rand(4, 2)
    soft = dqn.DQNAgent(9, embeddings, dqn.DQNConfig(**DQN_TINY, target="munchausen", munchausen_alpha=0.0, munchausen_tau=1e-4))
    hard = dqn.DQNAgent(9, embeddings, dqn.DQNConfig(**DQN_TINY, target="dqn"))
    hard.load_state_dict(soft.state_dict())
    torch.testing.assert_close(dqn.td_target(soft, _batch()), dqn.td_target(hard, _batch()), rtol=0, atol=1e-3)


def test_dqn_trains_from_the_seeds_initial_weights_acts_greedily_and_round_trips_a_checkpoint():
    results = {t: dqn.train(tiny_env(), dqn.DQNConfig(**DQN_TINY, target=t), 0) for t in dqn.TARGETS}
    assert len({r.parameter_sha256["initial"] for r in results.values()}) == 1  # the same seed builds the same network
    assert len({parameter_sha256(r.agent) for r in results.values()}) == 3  # the targets differ, so the learned weights do
    agent = results["double"].agent
    obs, _ = tiny_env().reset(seed=0)
    p = agent.probs(obs)
    assert p.sum() == 1 and p.max() == 1 and agent.choose(obs, np.random.default_rng(0)) == agent.choose(obs, None, greedy=True)
    loaded, decisions = dqn.load_checkpoint(dqn.checkpoint_bytes(agent, 300))
    assert decisions == 300 and parameter_sha256(loaded) == parameter_sha256(agent) and loaded.cfg == agent.cfg
    assert len(results["dqn"].episode_failure) == 300 // 6


# --- PPO ---------------------------------------------------------------------------------------------------------------------------


def test_gae_matches_the_recursion_written_out_and_does_not_bootstrap_across_an_episode_end():
    rewards = np.array([[1.0], [2.0], [3.0]])
    values = np.array([[0.5], [0.4], [0.3]])
    dones = np.array([[0.0], [1.0], [0.0]])
    adv = ppo.gae(rewards, values, dones, np.array([0.2]), gamma=0.9, lam=0.5)
    d2 = 3.0 + 0.9 * 0.2 - 0.3
    d1 = 2.0 - 0.4  # done: no bootstrap
    d0 = 1.0 + 0.9 * 0.4 - 0.5
    np.testing.assert_allclose(adv[:, 0], [d0 + 0.45 * d1, d1, d2])


@pytest.mark.parametrize("bad", [{"batch_size": 100}, {"total_quarters": 40}, {"ent_coef": -0.1}, {"gae_lambda": 0.0}])
def test_ppo_config_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        ppo.PPOConfig(**{**PPO_TINY, **bad})


def test_ppo_runs_whole_rollouts_from_the_shared_reset_seeds_and_round_trips_a_checkpoint():
    seeds = []

    def make_env():
        env = tiny_env()
        reset = env.reset

        def recording_reset(*, seed=None, options=None):
            seeds.append(seed)
            return reset(seed=seed, options=options)

        env.reset = recording_reset
        return env

    cfg = ppo.PPOConfig(**PPO_TINY)
    assert cfg.rollouts == 300 // 48
    result = ppo.train(make_env, cfg, 0)
    assert seeds == [training_reset_seed(0, e) for e in range(len(seeds))]  # every episode started once, in order
    assert len(result.episode_failure) == cfg.rollouts * 48 // 6  # whole episodes: 6 quarters each, all finished here
    agent = result.agent
    loaded, decisions = ppo.load_checkpoint(ppo.checkpoint_bytes(agent, 288))
    assert decisions == 288 and parameter_sha256(loaded) == parameter_sha256(agent)
    obs, _ = tiny_env().reset(seed=0)
    assert agent.probs(obs).sum() == pytest.approx(1.0) and agent.temperature() == 0.01


# --- the driver --------------------------------------------------------------------------------------------------------------------

TINY_SAC = ["learning_starts=48", "batch_size=32", "hidden_dim=16", "dual_update_every=40"]
TINY_OTHERS = ["double-dqn:batch_size=16", "double-dqn:hidden_dim=16", "ppo:n_envs=2", "ppo:n_steps=8", "ppo:batch_size=16",
               "ppo:n_epochs=2", "ppo:hidden_dim=16"]  # fmt: skip


def test_driver_trains_several_comparators_on_the_same_seed_and_pairs_each_with_the_reference(tmp_path):
    cmd = [sys.executable, "experiments/train_comparators.py", "--tier", "dev", "--condition", "c-given", "--class-sizes", "2", "1",
           "--seeds", "0", "1", "--quarters", "240", "--episodes", "2", "--workers", "1", "--comparator", "sac", "state-sac",
           "double-dqn", "ppo", "--set", "temperature=fixed", "alpha=0.03", *TINY_SAC, "--set-comparator", "sac:alpha=0.1", *TINY_OTHERS,
           "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OCMDP_CANARY": "tiny"})
    assert result.returncode == 0, result.stderr
    (report_path,) = tmp_path.glob("comparators_*.json")
    report = json.loads(report_path.read_text())
    assert report["families"] == {"oc-sac": "sac", "sac": "sac", "state-sac": "sac", "double-dqn": "dqn", "ppo": "ppo"}
    configs = report["agent_config"]
    assert (configs["oc-sac"]["alpha"], configs["sac"]["alpha"], configs["state-sac"]["alpha"]) == (0.03, 0.1, 0.03)
    assert configs["state-sac"]["state_entropy"] == 0.1 and configs["oc-sac"]["state_entropy"] == 0.0
    assert configs["double-dqn"]["batch_size"] == 16 and configs["double-dqn"]["lr"] == 6.3e-4 and configs["ppo"]["ent_coef"] == 0.01
    runs = {(r["variant"], r["seed"]): r for r in report["runs"]}
    for seed in (0, 1):
        initial = {runs[(v, seed)]["parameter_sha256"]["initial"] for v in ("oc-sac", "sac", "state-sac")}
        assert len(initial) == 1  # the SAC-family agents of a seed start from the same weights
        assert runs[("ppo", seed)]["decisions_trained"] == 240 and runs[("double-dqn", seed)]["decisions_trained"] == 240
    summary = report["summary"]["0.0"]
    for comparator in ("sac", "state-sac", "double-dqn", "ppo"):
        assert summary[f"{comparator} minus oc-sac (paired by seed)"]["n"] == 2
    assert "ppo - oc-sac" in result.stdout


@pytest.mark.parametrize("extra", [["--comparator", "sac", "sac"], ["--comparator", "ppo", "--reference", "ppo"],
                                   ["--comparator", "sac", "--set-comparator", "ppo:ent_coef=0.1"],
                                   ["--comparator", "sac", "--set-comparator", "learning_starts=10"],
                                   ["--comparator", "ppo", "--set-comparator", "ppo:total_quarters=10"],
                                   ["--comparator", "double-dqn", "--set-comparator", "double-dqn:target=dqn"]])  # fmt: skip
def test_driver_refuses_ill_formed_comparator_settings(tmp_path, extra):
    cmd = [sys.executable, "experiments/train_comparators.py", "--tier", "dev", "--condition", "c-given", "--out", str(tmp_path), *extra]
    assert subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode != 0


def test_the_driver_summary_survives_a_variant_whose_every_run_diverged():
    sys.path.insert(0, str(ROOT / "experiments"))
    import train_comparators

    def finished(variant, seed, rate):
        return {"variant": variant, "seed": seed, "sigma": 0.0, "expected_failure_rate": [rate], "argmax": {"expected_failure_rate": [rate]},
                "policy_entropy": {"action": 1.0, "within_class": 0.5}, "H_pushforward": 1.0, "alpha_at_evaluation": 0.03}  # fmt: skip

    runs = [finished("oc-sac", k, 0.14 + 0.001 * k) for k in range(3)] + [finished("sac", 0, 0.15)]
    runs += [{"variant": "m-dqn", "seed": k, "sigma": 0.0, "diverged": "DQN loss is not finite"} for k in range(3)]
    baselines = {"uniform": {"expected_failure_rate": [0.25, 0.25]}, "oracle[replans every quarter]": {"expected_failure_rate": [0.12, 0.13]}}
    summary = train_comparators.summarise(runs, baselines, 0.0, ("oc-sac", "sac", "m-dqn"))
    assert summary["m-dqn"] == {"runs": 3, "diverged": 3, "runs_learned": 0}
    assert summary["m-dqn minus oc-sac (paired by seed)"] == {"n": 0, "seeds": []}
    assert summary["sac"]["ci95"] is None and summary["sac minus oc-sac (paired by seed)"]["ci95"] is None  # one seed: no interval, not a zero-width one


def test_driver_runs_on_a_measured_instance_with_the_hard_class_map_and_the_similarity_form(tmp_path):
    cmd = [sys.executable, "experiments/train_comparators.py", "--tier", "dev", "--condition", "c-given", "--instance",
           "maltas-wood-2019-efaecalis-15drug", "--seeds", "0", "--quarters", "240", "--episodes", "2", "--workers", "1", "--comparator",
           "sac", "sim-sac", "--set", "temperature=fixed", "alpha=0.1", "class_map=1,3,1,3,1,1,1,2,1,1", *TINY_SAC, "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OCMDP_CANARY": "tiny"})
    assert result.returncode == 0, result.stderr
    (report_path,) = tmp_path.glob("comparators_*.json")
    report = json.loads(report_path.read_text())
    assert report["class_structure"]["data_instance"] == "maltas-wood-2019-efaecalis-15drug"
    assert report["class_structure"]["class_sizes"] == [1, 3, 1, 3, 1, 1, 1, 2, 1, 1]
    assert report["agent_config"]["oc-sac"]["class_map"] == "1,3,1,3,1,1,1,2,1,1" and report["agent_config"]["sim-sac"]["entropy"] == "similarity"
    assert len(report["instance"]["cross_resistance"]) == 15

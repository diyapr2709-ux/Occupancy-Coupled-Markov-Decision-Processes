"""PPO with an entropy bonus over drugs on the quarterly decision: an on-policy comparator.

The actor is the project's pairwise policy head (ocmdp.components.policy_head), the same
network the SAC agents use, and the value network is a state MLP of the same width, so
the agents differ only in the algorithm. The loss is the clipped surrogate plus vf_coef
times the value regression minus ent_coef times the entropy of the policy over drugs,
with generalised advantage estimation over rollouts of n_steps quarterly decisions in
each of n_envs environments.

Defaults are the published small-task configuration: RL Baselines3 Zoo hyperparams/ppo.yml,
the CartPole-v1 block (the one sized closest to this budget: n_envs 8, n_steps 32, batch
256, 20 epochs, gae_lambda 0.8, learning rate falling linearly from 1e-3 and clip range
from 0.2), with Stable-Baselines3's PPO defaults for vf_coef (0.5), max_grad_norm (0.5),
advantage normalisation per minibatch and the Adam epsilon (1e-5). Changed, and said so:
ent_coef 0.01, CleanRL's default, in place of the block's 0.0, since the comparator is
defined by its entropy bonus and ent_coef is the hyperparameter tuned at parity (it weighs
entropy against advantages normalised per minibatch, so its scale is not the SAC agents'
scaled reward per nat and its tuning grid is its own); gamma is
the project's per-quarter discount, as for every agent; the networks are the project's at
width 128 with ReLU and PyTorch's default initialisation, in place of [64, 64] tanh with
orthogonal initialisation. The library evaluates PPO by its most probable action, so its
evaluation in this project's reports is the most-probable-drug mode, reported beside the
sampled one. The block was tuned at 1e5 steps. Only whole rollouts are run, so training uses
floor(total_quarters / (n_envs n_steps)) rollouts, never more decisions than the other
agents. The episode end at the horizon is terminal, as it is for the SAC agents.

The environments draw their training episodes from the reset seeds oc_sac.train uses, in
the order the environments start them, so the set of training episodes is shared.
"""

import io
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from ocmdp.agents.oc_sac import TrainResult, parameter_sha256
from ocmdp.agents.quarters import play_quarter, training_reset_seed
from ocmdp.components.policy_head import MixingPolicyHead
from ocmdp.eval.seeds import policy_rng
from ocmdp.objectives.pushforward_entropy import categorical_entropy

CHECKPOINT_FORMAT = 1


@dataclass(frozen=True)
class PPOConfig:
    total_quarters: int = 12_000
    n_envs: int = 8
    n_steps: int = 32  # quarterly decisions per environment per rollout
    batch_size: int = 256
    n_epochs: int = 20
    gamma: float = 0.97  # per quarter, the project's discount for every agent
    gae_lambda: float = 0.8
    learning_rate: float = 1e-3  # falls linearly to 0 over training
    clip_range: float = 0.2  # falls linearly to 0 over training
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    hidden_dim: int = 128
    reward_scale: float = 10.0
    drug_embedding: str = "mechanism"

    def __post_init__(self):
        if self.drug_embedding not in ("mechanism", "one_hot"):
            raise ValueError(f"drug_embedding must be 'mechanism' or 'one_hot', got {self.drug_embedding!r}")
        rollout = self.n_envs * self.n_steps
        if not (self.n_envs >= 1 and self.n_steps >= 1 and 1 <= self.batch_size <= rollout and self.n_epochs >= 1):
            raise ValueError("need positive n_envs, n_steps and n_epochs, and a batch no larger than one rollout")
        if self.total_quarters < rollout:
            raise ValueError(f"total_quarters {self.total_quarters} is shorter than one rollout of {rollout} decisions")
        if not (math.isfinite(self.ent_coef) and self.ent_coef >= 0 and 0 < self.gae_lambda <= 1 and self.clip_range > 0 and self.learning_rate > 0):
            raise ValueError("need ent_coef >= 0, gae_lambda in (0, 1], and positive clip range and learning rate")

    @property
    def rollouts(self) -> int:
        return self.total_quarters // (self.n_envs * self.n_steps)


class PPOAgent(nn.Module):
    def __init__(self, obs_dim: int, embeddings: torch.Tensor, cfg: PPOConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.register_buffer("embeddings", embeddings)
        hidden = cfg.hidden_dim
        self.actor = MixingPolicyHead(obs_dim, embeddings.shape[1], hidden)
        self.value = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.entropy_floor = self.entropy_max = self.entropy_target = None  # the entropy coefficient is fixed, not learned to a target

    def policy(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, S) observations -> (B, A) probabilities over drugs."""
        return self.actor(obs, self.embeddings)

    def probs(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            probs = self.policy(torch.as_tensor(obs, dtype=torch.float32)[None])
        return probs[0].double().numpy()

    def choose(self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False) -> int:
        p = self.probs(obs)
        if greedy:
            return int(p.argmax())
        return int(rng.choice(len(p), p=p / p.sum()))

    def temperature(self) -> float:
        return self.cfg.ent_coef


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_values: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """(T, E) rewards, values and done flags of each step, (E,) values after the last step -> (T, E) advantages.

    A done step is not bootstrapped: its successor belongs to a new episode.
    """
    advantages = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1])
    for t in range(rewards.shape[0] - 1, -1, -1):
        following = last_values if t == rewards.shape[0] - 1 else values[t + 1]
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * following * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages


def train(make_env: Callable[[], object], cfg: PPOConfig, seed: int) -> TrainResult:
    """Train on cfg.n_envs environments from `make_env` for cfg.rollouts rollouts of n_envs x n_steps quarterly decisions."""
    torch.manual_seed(seed)
    envs = [make_env() for _ in range(cfg.n_envs)]
    toy = envs[0].unwrapped
    if not toy.config.markov_observation:
        raise ValueError("train needs environments with markov_observation=True")
    n_drugs = toy.coupling.n_drugs
    embeddings = toy.coupling.matrix if cfg.drug_embedding == "mechanism" else np.eye(n_drugs)
    obs_dim = envs[0].observation_space.shape[0]
    agent = PPOAgent(obs_dim, torch.tensor(embeddings, dtype=torch.float32), cfg)
    optimiser = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
    rng, minibatch_rng = policy_rng(seed), np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
    result = TrainResult(agent)  # type: ignore[arg-type]
    result.parameter_sha256["initial"] = parameter_sha256(agent)

    episode = 0
    state = []  # per environment: [obs, info, failure sum, patients]
    for env in envs:
        obs, info = env.reset(seed=training_reset_seed(seed, episode))
        state.append([obs, info, 0.0, 0])
        episode += 1
    T, E = cfg.n_steps, cfg.n_envs
    for update in range(cfg.rollouts):
        obs_buf = np.zeros((T, E, obs_dim), dtype=np.float32)
        act_buf, logp_buf = np.zeros((T, E), dtype=np.int64), np.zeros((T, E), dtype=np.float32)
        rew_buf, done_buf, val_buf = np.zeros((T, E)), np.zeros((T, E)), np.zeros((T, E))
        for t in range(T):
            obs_buf[t] = np.stack([s[0] for s in state])
            with torch.no_grad():
                probs = agent.policy(torch.as_tensor(obs_buf[t])).double().numpy()
                val_buf[t] = agent.value(torch.as_tensor(obs_buf[t]))[:, 0].double().numpy()
            for i, env in enumerate(envs):
                p = probs[i] / probs[i].sum()
                drug = int(rng.choice(n_drugs, p=p))
                next_obs, reward, done, info, failures, n = play_quarter(env, drug, state[i][1], rng)
                act_buf[t, i], logp_buf[t, i] = drug, math.log(max(p[drug], 1e-12))
                rew_buf[t, i], done_buf[t, i] = cfg.reward_scale * reward, float(done)
                state[i][2] += failures
                state[i][3] += n
                if done:
                    result.episode_failure.append(state[i][2] / max(state[i][3], 1))
                    next_obs, info = env.reset(seed=training_reset_seed(seed, episode))
                    episode += 1
                    state[i][2], state[i][3] = 0.0, 0
                state[i][0], state[i][1] = next_obs, info
        with torch.no_grad():
            last_values = agent.value(torch.as_tensor(np.stack([s[0] for s in state])))[:, 0].double().numpy()
        advantages = gae(rew_buf, val_buf, done_buf, last_values, cfg.gamma, cfg.gae_lambda)
        returns = advantages + val_buf
        progress = 1.0 - (update + 1) * T * E / cfg.total_quarters  # the library's progress remaining once this rollout is collected
        for group in optimiser.param_groups:
            group["lr"] = progress * cfg.learning_rate
        clip = progress * cfg.clip_range
        flat = {"obs": torch.as_tensor(obs_buf.reshape(T * E, obs_dim)), "action": torch.as_tensor(act_buf.reshape(-1)),
                "logp": torch.as_tensor(logp_buf.reshape(-1)), "advantage": torch.as_tensor(advantages.reshape(-1), dtype=torch.float32),
                "return": torch.as_tensor(returns.reshape(-1), dtype=torch.float32)}  # fmt: skip
        for _ in range(cfg.n_epochs):
            order = minibatch_rng.permutation(T * E)
            for start in range(0, T * E, cfg.batch_size):
                mb = {k: v[order[start : start + cfg.batch_size]] for k, v in flat.items()}
                probs = agent.policy(mb["obs"])
                logp = probs.gather(1, mb["action"][:, None]).squeeze(1).clamp_min(1e-12).log()
                advantage = mb["advantage"]
                if len(advantage) > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                ratio = (logp - mb["logp"]).exp()
                policy_loss = -torch.minimum(advantage * ratio, advantage * ratio.clamp(1.0 - clip, 1.0 + clip)).mean()
                value_loss = ((agent.value(mb["obs"])[:, 0] - mb["return"]) ** 2).mean()
                loss = policy_loss - cfg.ent_coef * categorical_entropy(probs).mean() + cfg.vf_coef * value_loss
                if not torch.isfinite(loss):
                    error = FloatingPointError(f"PPO loss is not finite ({loss.item()}); training diverged")
                    error.decisions = (update + 1) * T * E
                    raise error
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optimiser.step()
    return result


def checkpoint_bytes(agent: PPOAgent, decisions: int) -> bytes:
    """The agent's weights and what rebuilds it, after `decisions` training decisions; read back by load_checkpoint."""
    buffer = io.BytesIO()
    torch.save({"format": CHECKPOINT_FORMAT, "kind": "ppo", "decisions": decisions, "obs_dim": agent.obs_dim, "config": asdict(agent.cfg),
                "state_dict": agent.state_dict()}, buffer)  # fmt: skip
    return buffer.getvalue()


def load_checkpoint(source: bytes) -> tuple[PPOAgent, int]:
    """The agent a PPO checkpoint holds and the training decisions it had seen, loaded with weights_only."""
    data = torch.load(io.BytesIO(source), weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT or data.get("kind") != "ppo":
        raise ValueError("not a PPO checkpoint of format 1")
    with torch.random.fork_rng(devices=[]):
        agent = PPOAgent(data["obs_dim"], data["state_dict"]["embeddings"], PPOConfig(**data["config"]))
    agent.load_state_dict(data["state_dict"])
    return agent, data["decisions"]

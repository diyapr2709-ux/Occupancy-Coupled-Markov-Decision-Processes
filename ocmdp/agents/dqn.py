"""Deep Q-learning comparators on the quarterly decision: DQN, Double DQN and Munchausen DQN.

One Q-network, the project's pairwise scorer (ocmdp.components.pairwise) at the SAC
critics' width, so every agent sees each drug through the same embedding and drugs whose
embeddings tie get tied values. Only the target differs between the three:

    dqn         r + gamma max_a' Qbar(s', a')
    double      r + gamma Qbar(s', argmax_a' Q(s', a'))
    munchausen  r + m_alpha [tau log pibar(a | s)]_{l0}^0 + gamma sum_a' pibar(a' | s') (Qbar(s', a') - tau log pibar(a' | s')),
                pibar = softmax(Qbar / tau)

with Qbar the target network, done transitions not bootstrapped. The Munchausen target
is entropy-regularised over drugs, so it is the value-based counterpart of drug-level SAC.

Defaults are the published small-task configuration: the optimisation block of RL
Baselines3 Zoo hyperparams/dqn.yml marked "Tuned" for Acrobot-v1 and LunarLander-v3
(identical values; lr 6.3e-4, batch 128, buffer 50000, learning_starts 0, target update
every 250 decisions, train every 4 with one gradient step per decision collected,
exploration from 1 to 0.1 over the first 12% of decisions), Stable-Baselines3's DQN
defaults for the loss (Huber) and gradient clipping (10), and the Munchausen RL paper's
tau 0.03, alpha 0.9, l0 -1. Changed or carried over, and said so: the discount is the
project's per-quarter gamma and the reward the project's scaled per-quarter reward (10 x
the mean per-patient reward, so between -10 and 0), as for every agent, and the network is
the pairwise scorer at width 128 in place of a [256, 256] MLP. Stable-Baselines3's DQN has
no double target, so the block was tuned with the plain max target; double and Munchausen
reuse it unchanged. The block was tuned at 1e5 steps and its target interval (250) is not
rescaled to the run length. Munchausen's tau is in reward units and comes from rewards
clipped to [-1, 1]; here a typical per-quarter reward is between -1 and -3, so tau keeps
about the same size relative to it, but it is a hyperparameter to tune, not a transferred
optimum. The horizon is the end of a finite task whose elapsed time the observation
carries, so it is terminal and not bootstrapped (the library bootstraps time limits).

Training explores epsilon-greedily over drugs; the trained agent acts greedily, as the
library evaluates it, so its sampled and most-probable evaluations coincide.
"""

import copy
import io
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ocmdp.agents.oc_sac import TrainResult, _Replay, parameter_sha256
from ocmdp.agents.quarters import play_quarter, training_reset_seed
from ocmdp.components.pairwise import PairwiseScorer
from ocmdp.eval.seeds import policy_rng

CHECKPOINT_FORMAT = 1
TARGETS = ("dqn", "double", "munchausen")


@dataclass(frozen=True)
class DQNConfig:
    total_quarters: int = 12_000
    target: str = "double"
    learning_starts: int = 0
    buffer_size: int = 50_000
    batch_size: int = 128
    gamma: float = 0.97  # per quarter, the project's discount for every agent
    lr: float = 6.3e-4
    target_update_interval: int = 250  # decisions between hard copies of the online network into the target
    train_freq: int = 4  # decisions between training rounds
    gradient_steps: int = 4  # per training round: the library's -1, one per decision collected since the last round
    exploration_fraction: float = 0.12
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.1
    max_grad_norm: float = 10.0
    hidden_dim: int = 128
    reward_scale: float = 10.0
    munchausen_tau: float = 0.03
    munchausen_alpha: float = 0.9
    munchausen_clip: float = -1.0
    drug_embedding: str = "mechanism"

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {self.target!r}")
        if self.drug_embedding not in ("mechanism", "one_hot"):
            raise ValueError(f"drug_embedding must be 'mechanism' or 'one_hot', got {self.drug_embedding!r}")
        if not (0 <= self.learning_starts < self.total_quarters and self.batch_size >= 1 and self.train_freq >= 1 and self.gradient_steps >= 1):
            raise ValueError("need 0 <= learning_starts < total_quarters and positive batch size, train frequency and gradient steps")
        if not (0 < self.exploration_fraction <= 1 and 0 <= self.exploration_final_eps <= self.exploration_initial_eps <= 1):
            raise ValueError("need an exploration fraction in (0, 1] and 0 <= final eps <= initial eps <= 1")
        if not (self.munchausen_tau > 0 and 0 <= self.munchausen_alpha <= 1 and self.munchausen_clip < 0 and math.isfinite(self.munchausen_clip)):
            raise ValueError("need munchausen_tau > 0, munchausen_alpha in [0, 1] and a finite munchausen_clip < 0")

    def epsilon(self, decisions: int) -> float:
        """The library's linear schedule: initial eps falling to final eps over the first exploration_fraction of training."""
        progress = min(1.0, decisions / (self.exploration_fraction * self.total_quarters))
        return self.exploration_initial_eps + progress * (self.exploration_final_eps - self.exploration_initial_eps)


class DQNAgent(nn.Module):
    def __init__(self, obs_dim: int, embeddings: torch.Tensor, cfg: DQNConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.register_buffer("embeddings", embeddings)
        self.q = PairwiseScorer(obs_dim, embeddings.shape[1], cfg.hidden_dim)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        # no temperature range: the Munchausen tau is fixed, and plain and double DQN have none
        self.entropy_floor = self.entropy_max = self.entropy_target = None

    def values(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        """(B, S) observations -> (B, A) action values of the online or the target network."""
        return (self.q_target if target else self.q)(obs, self.embeddings)[0]

    def probs(self, obs: np.ndarray) -> np.ndarray:
        """The greedy policy at one observation, as a distribution over drugs (ties go to the lowest index)."""
        with torch.no_grad():
            values = self.values(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
        return np.eye(len(values))[int(values.argmax())]

    def choose(self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False) -> int:
        """The greedy drug; `rng` and `greedy` are accepted so every agent is evaluated through one interface."""
        return int(self.probs(obs).argmax())

    def temperature(self) -> float:
        """The entropy temperature of the target: Munchausen's tau, none for plain and double DQN."""
        return self.cfg.munchausen_tau if self.cfg.target == "munchausen" else 0.0


def td_target(agent: DQNAgent, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The (B,) regression target of the configured DQN variant for a replay batch."""
    cfg = agent.cfg
    reward, done, next_obs = batch["reward"], batch["done"], batch["next_obs"]
    with torch.no_grad():
        next_target = agent.values(next_obs, target=True)
        if cfg.target == "dqn":
            next_value = next_target.max(-1).values
        elif cfg.target == "double":
            next_value = next_target.gather(1, agent.values(next_obs).argmax(-1, keepdim=True)).squeeze(1)
        else:
            tau = cfg.munchausen_tau
            log_pi_next = F.log_softmax(next_target / tau, dim=-1)
            next_value = (log_pi_next.exp() * (next_target - tau * log_pi_next)).sum(-1)
            log_pi = F.log_softmax(agent.values(batch["obs"], target=True) / tau, dim=-1).gather(1, batch["action"][:, None]).squeeze(1)
            reward = reward + cfg.munchausen_alpha * (tau * log_pi).clamp(cfg.munchausen_clip, 0.0)
        return reward + cfg.gamma * (1.0 - done) * next_value


def train(env, cfg: DQNConfig, seed: int) -> TrainResult:
    """Train on `env` for cfg.total_quarters quarterly decisions, with the reset seeds and random streams oc_sac.train uses."""
    torch.manual_seed(seed)
    toy = env.unwrapped
    if not toy.config.markov_observation:
        raise ValueError("train needs an environment with markov_observation=True")
    n_drugs = toy.coupling.n_drugs
    embeddings = toy.coupling.matrix if cfg.drug_embedding == "mechanism" else np.eye(n_drugs)
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, torch.tensor(embeddings, dtype=torch.float32), cfg)
    optimiser = torch.optim.Adam(agent.q.parameters(), lr=cfg.lr)
    replay = _Replay(min(cfg.buffer_size, cfg.total_quarters), obs_dim, n_drugs)
    no_base = np.zeros(n_drugs, dtype=np.float32)
    rng, sample_rng = policy_rng(seed), np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
    result = TrainResult(agent)  # type: ignore[arg-type]
    result.parameter_sha256["initial"] = parameter_sha256(agent)

    decisions, episode = 0, 0
    while decisions < cfg.total_quarters:
        obs, info = env.reset(seed=training_reset_seed(seed, episode))
        done, failure_sum, steps = False, 0.0, 0
        while not done and decisions < cfg.total_quarters:
            drug = int(rng.integers(n_drugs)) if rng.random() < cfg.epsilon(decisions) else agent.choose(obs, rng)
            next_obs, reward, done, info, failures, n = play_quarter(env, drug, info, rng)
            failure_sum, steps = failure_sum + failures, steps + n
            replay.add(obs, no_base, drug, cfg.reward_scale * reward, 0.0, next_obs, no_base, float(done))
            obs, decisions = next_obs, decisions + 1
            if decisions % cfg.target_update_interval == 0:
                agent.q_target.load_state_dict(agent.q.state_dict())
            if decisions > cfg.learning_starts and decisions % cfg.train_freq == 0:
                for _ in range(cfg.gradient_steps):
                    batch = replay.sample(cfg.batch_size, sample_rng)
                    taken = agent.values(batch["obs"]).gather(1, batch["action"][:, None]).squeeze(1)
                    loss = F.smooth_l1_loss(taken, td_target(agent, batch))
                    if not torch.isfinite(loss):
                        error = FloatingPointError(f"DQN loss is not finite ({loss.item()}); training diverged")
                        error.decisions = decisions
                        raise error
                    optimiser.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.q.parameters(), cfg.max_grad_norm)
                    optimiser.step()
        result.episode_failure.append(failure_sum / max(steps, 1))
        episode += 1
    return result


def checkpoint_bytes(agent: DQNAgent, decisions: int) -> bytes:
    """The agent's weights and what rebuilds it, after `decisions` training decisions; read back by load_checkpoint."""
    buffer = io.BytesIO()
    torch.save({"format": CHECKPOINT_FORMAT, "kind": "dqn", "decisions": decisions, "obs_dim": agent.obs_dim, "config": asdict(agent.cfg),
                "state_dict": agent.state_dict()}, buffer)  # fmt: skip
    return buffer.getvalue()


def load_checkpoint(source: bytes) -> tuple[DQNAgent, int]:
    """The agent a DQN checkpoint holds and the training decisions it had seen, loaded with weights_only."""
    data = torch.load(io.BytesIO(source), weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT or data.get("kind") != "dqn":
        raise ValueError("not a DQN checkpoint of format 1")
    with torch.random.fork_rng(devices=[]):
        agent = DQNAgent(data["obs_dim"], data["state_dict"]["embeddings"], DQNConfig(**data["config"]))
    agent.load_state_dict(data["state_dict"])
    return agent, data["decisions"]

"""The plain-MDP counterparts of the OC-MDP's planner and observation: labelled comparators, not the method.

Both answer one question, how much modelling the occupancy coupling is worth against treating stewardship as an
ordinary memoryless MDP over resistance, and both leave the environment's true kernel untouched: only what the
planner models, or what the agent sees, changes.

    MemorylessReplanner(env)   the repository's every-quarter replanner (ocmdp.baselines.oracle.FullInformationOracle)
                               with every setting equal, planning on a model of the same instance whose occupancy is
                               this quarter's share (lam = 0, delay = 0) from the true resistance with nothing pending
    calibrate(env, ...)        a memoryless law fitted by least squares to quarterly transitions of the true kernel
                               under a fixed exploration policy: per mechanism, a background pressure, a response to
                               this quarter's share and a reversion rate (AffineMemorylessMeanField)
    MemorylessReplanner(env, law=calibrate(...)) the calibrated memoryless replanner: the best memoryless one-step
                               model of the instance in that class, not the coupled model's own rates with the memory cut
    DelayAwareReplanner(env, law=calibrate(..., lag=delay)) the calibrated delay-aware replanner: lam = 0 but the
                               instance's delay and its pending quarters (AffineDelayedMeanField), so that knowing the
                               delay and knowing the memory lam can be told apart; the uncalibrated delay-aware
                               replanner is ocmdp.baselines.oracle.FullInformationOracle(env, lam=0.0, replan_every=1)
    PlainMDPView(env)          the method's observation with the visible occupancy, this quarter's counts and the
                               pending occupancy set to zero: the agent sees resistance and the elapsed fraction only
    PlainMDPView(env, native=True) the same information with the zeroed entries removed, a sensitivity check of zeroing

The view is an explicit exception to the rule that the observation carries the pending occupancy: it exists to
measure what that observation is worth. The rule still holds for the method's own observation, which
train_agent.make_env asserts before the view is applied on top of it.

The view zeroes rather than removes, so the observation keeps its width and an agent built on it from a given seed
starts from the same initial weights as one built on the full observation. A zero input contributes nothing to the
first layer and receives no gradient, so the weights that read it keep their initial values, and the networks compute
a function of resistance and time alone.
"""

from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from ocmdp.baselines.heuristics import HeuristicPolicy
from ocmdp.baselines.oracle import FullInformationOracle
from ocmdp.components.constraint_filter import sample_feasible
from ocmdp.core.selection import failure_probability, resistance_step
from ocmdp.envs.toy import ToyConfig
from ocmdp.envs.wrappers import MechanismObservation
from ocmdp.theory.mean_field import MeanFieldModel, MeanFieldState

MEMORYLESS_REPLANNER = "memoryless replanner"
CALIBRATED_REPLANNER = "calibrated memoryless replanner"
DELAY_AWARE_REPLANNER = "delay-aware replanner"
CALIBRATED_DELAY_AWARE_REPLANNER = "calibrated delay-aware replanner"


class MemorylessMeanField(MeanFieldModel):
    """The instance's mean-field model with lam = 0 and delay = 0: a quarter's selection pressure is that quarter's share."""

    def __init__(self, config: ToyConfig):
        super().__init__(replace(config, lam=0.0, delay=0))

    @staticmethod
    def state_from_env(env) -> MeanFieldState:
        """The true resistance and occupancy at a quarter boundary, with the pending quarters the memoryless model has no place for dropped."""
        true = MeanFieldModel.state_from_env(env)
        return MeanFieldState(true.resistance, true.occupancy, ())


class AffineMemorylessMeanField(MemorylessMeanField):
    """A memoryless law with a background term, per mechanism j:

        r_j' = r_j + (background_j + response_j (d C)_j) (1 - r_j) - reversion_j r_j

    where d is this quarter's share. A memoryless model cannot see the pressure past prescribing still exerts, but
    fitted to data it absorbs its average into the background; with background 0, response kappa and reversion delta
    it is MemorylessMeanField. Everything but `simulate` is MemorylessMeanField's, so the planner treats it alike.
    """

    def __init__(self, config: ToyConfig, background, response, reversion):
        super().__init__(config)
        self.background, self.response, self.reversion = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (background, response, reversion))
        if not all(t.shape == (self.C.shape[1],) for t in (self.background, self.response, self.reversion)):
            raise ValueError(f"background, response and reversion need one value per mechanism ({self.C.shape[1]})")

    def simulate(self, schedule: torch.Tensor, state: MeanFieldState | None = None):
        """As MeanFieldModel.simulate: (..., Q, A) shares -> expected failure per quarter, resistance path, final state."""
        schedule = self._check_schedule(schedule)
        state = state or self.initial_state()
        r = torch.as_tensor(state.resistance).to(torch.float64).expand(*schedule.shape[:-2], -1)
        fails, rs = [], [r]
        for q in range(schedule.shape[-2]):
            p = schedule[..., q, :]
            fails.append((p * failure_probability(r, self.C)).sum(-1))
            r = resistance_step(r, self.background + self.response * (p @ self.C), 1.0, self.reversion)
            rs.append(r)
        return torch.stack(fails, -1), torch.stack(rs, -2), MeanFieldState(r, schedule[..., -1, :], ())


class AffineDelayedMeanField(MeanFieldModel):
    """lam = 0 with the instance's delay, and AffineMemorylessMeanField's law per mechanism j:

        r_j' = r_j + (background_j + response_j (s C)_j) (1 - r_j) - reversion_j r_j

    where s is the share prescribed `delay` quarters earlier, or the occupancy the episode started from while nothing
    has yet reached the kernel. Its state is the true one, pending quarters included: it knows what has been
    prescribed but not yet felt, and nothing of the memory lam. With background 0, response kappa and reversion delta
    it is MeanFieldModel at lam = 0.
    """

    def __init__(self, config: ToyConfig, background, response, reversion):
        super().__init__(replace(config, lam=0.0))
        self.background, self.response, self.reversion = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (background, response, reversion))
        if not all(t.shape == (self.C.shape[1],) for t in (self.background, self.response, self.reversion)):
            raise ValueError(f"background, response and reversion need one value per mechanism ({self.C.shape[1]})")

    def simulate(self, schedule: torch.Tensor, state: MeanFieldState | None = None):
        """As MeanFieldModel.simulate: (..., Q, A) shares -> expected failure per quarter, resistance path, final state."""
        schedule = self._check_schedule(schedule)
        state = state or self.initial_state()
        batch = schedule.shape[:-2]
        as64 = lambda t: torch.as_tensor(t).to(torch.float64)  # noqa: E731
        r = as64(state.resistance).expand(*batch, -1)
        share = as64(state.occupancy).expand(*batch, -1)
        pending = [as64(d).expand(*batch, -1) for d in state.pending]
        fails, rs = [], [r]
        for q in range(schedule.shape[-2]):
            p = schedule[..., q, :]
            fails.append((p * failure_probability(r, self.C)).sum(-1))
            pending.append(p)
            if len(pending) > self.config.delay:
                share = pending.pop(0)
            r = resistance_step(r, self.background + self.response * (share @ self.C), 1.0, self.reversion)
            rs.append(r)
        return torch.stack(fails, -1), torch.stack(rs, -2), MeanFieldState(r, share, tuple(pending))


class MemorylessReplanner(FullInformationOracle):
    """FullInformationOracle replanning every quarter, planning on a memoryless model; executed on the true environment.

    Planner settings (steps, refine_steps, n_random, seed) pass through unchanged, so with none given it is the
    repository's every-quarter replanner in every respect but its model: MemorylessMeanField, or with `law` (a
    calibrate() result) AffineMemorylessMeanField at the fitted values.
    """

    def __init__(self, env, name: str = MEMORYLESS_REPLANNER, law: dict | None = None, **planner_settings):
        super().__init__(env, replan_every=1, name=name, **planner_settings)
        config = self.env.config
        self.model = MemorylessMeanField(config) if law is None else AffineMemorylessMeanField(config, law["background"], law["response"], law["reversion"])


class DelayAwareReplanner(FullInformationOracle):
    """FullInformationOracle replanning every quarter on AffineDelayedMeanField at a fitted law (calibrate with
    lag = the instance's delay), from the true resistance and pending quarters; executed on the true environment."""

    def __init__(self, env, law: dict, name: str = CALIBRATED_DELAY_AWARE_REPLANNER, **planner_settings):
        super().__init__(env, replan_every=1, name=name, **planner_settings)
        self.model = AffineDelayedMeanField(self.env.config, law["background"], law["response"], law["reversion"])


class RandomClassPerQuarter(HeuristicPolicy):
    """The calibration's exploration policy: at each quarter boundary one mechanism class drawn uniformly at random from
    the episode's policy stream, its drugs given in equal shares for the whole quarter (through the constraint filter)."""

    name = "random class per quarter"

    def __init__(self, classes: list[tuple[int, ...]], n_drugs: int):
        self._rows = np.zeros((len(classes), n_drugs))
        for c, members in enumerate(classes):
            self._rows[c, list(members)] = 1.0 / len(members)
        self.reset()

    def reset(self) -> None:
        self._quarter, self._row = None, None

    def act(self, obs: np.ndarray, info: dict, rng: np.random.Generator) -> int:
        if info["quarter"] != self._quarter:
            self._quarter, self._row = info["quarter"], self._rows[rng.integers(len(self._rows))]
        return sample_feasible(self._row, info["action_mask"], rng)


def quarterly_shares(log, n_drugs: int) -> np.ndarray:
    """(Q, A) realised share of each drug in each quarter of an episode."""
    quarters = log.resistance.shape[0] - 1
    counts = np.zeros((quarters, n_drugs))
    np.add.at(counts, (log.decision_quarter, log.actions), 1.0)
    return counts / counts.sum(axis=1, keepdims=True)


def driving_shares(log, n_drugs: int, lag: int) -> np.ndarray:
    """(Q, A) the share that drives each quarter's close under lam = 0 and delay `lag`: quarter q - lag's share, or the
    occupancy the episode started from for the first `lag` quarters. With lag 0 it is quarterly_shares."""
    shares = quarterly_shares(log, n_drugs)
    if lag == 0:
        return shares
    start = np.tile(np.asarray(log.occupancy[0], dtype=np.float64), (min(lag, len(shares)), 1))
    return np.concatenate([start, shares[: len(shares) - lag]])


def fit_law(logs: list, cross_resistance: np.ndarray, lag: int = 0) -> dict:
    """Least-squares fit of the affine law per mechanism (AffineMemorylessMeanField at lag 0, AffineDelayedMeanField at
    the instance's delay), from the episodes' quarterly transitions.

    The response to the driving share s of mechanism j (driving_shares) is x_j = (s C)_j (1 - r_j), the background enters as (1 - r_j)
    and reversion as -r_j; no intercept, since the law has none. Background and response are held non-negative, as
    selection pressure is: the fit takes the least-squares solution over the four sets of those two coefficients left
    free or fixed at zero, among those whose free coefficients come out non-negative, with the smallest residual (exact
    for two sign constraints). The fit fails (`failed` names why) where reversion is not positive or background +
    response + reversion exceeds one, outside which the law can leave [0, 1].
    """
    C = np.asarray(cross_resistance, dtype=np.float64)
    r_before, r_after, pressure = [], [], []
    for log in logs:
        r = np.asarray(log.resistance, dtype=np.float64)
        r_before.append(r[:-1])
        r_after.append(r[1:])
        pressure.append(driving_shares(log, C.shape[0], lag) @ C)
    r0, r1, pi = np.concatenate(r_before), np.concatenate(r_after), np.concatenate(pressure)
    y = r1 - r0
    n_mech = C.shape[1]
    law = {name: np.zeros(n_mech) for name in ("background", "response", "reversion", "r2")}
    for j in range(n_mech):
        X = np.stack([1.0 - r0[:, j], pi[:, j] * (1.0 - r0[:, j]), -r0[:, j]], axis=1)
        best = None
        for free in ((0, 1, 2), (1, 2), (0, 2), (2,)):  # background and response free or fixed at zero; reversion always free
            coef = np.zeros(3)
            coef[list(free)] = np.linalg.lstsq(X[:, list(free)], y[:, j], rcond=None)[0]
            if coef[0] < 0 or coef[1] < 0:
                continue
            residual = float(np.sum((y[:, j] - X @ coef) ** 2))
            if best is None or residual < best[0]:
                best = (residual, coef)
        residual, coef = best  # the last set, reversion alone, is always admissible
        total = float(np.sum((y[:, j] - y[:, j].mean()) ** 2))
        law["background"][j], law["response"][j], law["reversion"][j] = coef
        law["r2"][j] = 1.0 - residual / total if total > 0 else float("nan")
    failed = None
    if np.any(law["reversion"] <= 0):
        failed = f"reversion not positive on mechanisms {np.flatnonzero(law['reversion'] <= 0).tolist()}"
    elif np.any(law["background"] + law["response"] + law["reversion"] > 1):
        failed = f"background + response + reversion above one on mechanisms {np.flatnonzero(law['background'] + law['response'] + law['reversion'] > 1).tolist()}"
    return {**{k: v.tolist() for k, v in law.items()}, "transitions": int(len(y)), "failed": failed}


def calibrate(env, episodes: int, first_episode: int, lag: int = 0) -> dict:
    """Fit the affine law at `lag` (0: memoryless; the instance's delay: delay-aware) on `episodes` episodes of `env`'s
    true kernel, eval_seed(first_episode + e), under RandomClassPerQuarter. Evaluation episodes must be disjoint."""
    from ocmdp.eval.rollout import rollout
    from ocmdp.eval.seeds import eval_seed

    toy = env.unwrapped
    explore = RandomClassPerQuarter(toy.coupling.identical_row_classes(), toy.coupling.n_drugs)
    seeds = [eval_seed(first_episode + e) for e in range(episodes)]
    logs = [rollout(env, explore, seed) for seed in seeds]
    return {**fit_law(logs, toy.coupling.matrix, lag), "lag": lag, "episode_seeds": seeds, "policy": explore.name}


class PlainMDPView(gym.ObservationWrapper):
    """Zero every block of a MechanismObservation except resistance and the elapsed fraction of the horizon.

    The layout (ocmdp.envs.toy, ocmdp.envs.wrappers) is resistance (M), visible occupancy (K), elapsed fraction (1),
    this quarter's counts (K), then `delay` pending rows of K, with K the width of the drug map. The observation space
    is unchanged; with `native` the zeroed entries are removed instead, so the observation holds the M + 1 kept entries
    and a network built on it has a narrower first layer, with initial weights scaled to that width.
    """

    def __init__(self, env: gym.Env, native: bool = False):
        super().__init__(env)
        if not isinstance(env, MechanismObservation):
            raise ValueError(f"wrap the method's MechanismObservation over the toy environment, got {type(env).__name__}")
        toy = env.unwrapped
        if not toy.config.markov_observation:
            raise ValueError("the plain-MDP view is taken of the full Markov observation; markov_observation is off")
        m, k, delay = toy.coupling.n_mechanisms, env.mechanism_map.shape[1], toy.config.delay
        width = env.observation_space.shape[0]
        if width != m + k + 1 + k * (1 + delay):
            raise ValueError(f"an observation of {width} entries is not the toy layout for {m} mechanisms, map width {k}, delay {delay}")
        self.kept = np.zeros(width, dtype=bool)
        self.kept[:m] = True  # resistance
        self.kept[m + k] = True  # elapsed fraction of the horizon
        self.native = native
        self.observation_space = spaces.Box(0.0, 1.0, shape=(int(self.kept.sum()),), dtype=np.float32) if native else env.observation_space

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return (obs[self.kept] if self.native else np.where(self.kept, obs, 0.0)).astype(np.float32)

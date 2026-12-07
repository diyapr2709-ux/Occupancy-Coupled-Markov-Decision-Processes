"""Evaluation-time wrappers that degrade what an agent sees of resistance: diagnostics for partial observability.

Both wrap a MechanismObservation over the toy environment and leave the observation
space unchanged, so a checkpoint trained on the full observation runs on them as it is.
The resistance block is the first n_mechanisms entries of the observation (ocmdp.envs.toy).

    NoisyResistance(env, sd)        adds N(0, sd^2) to each resistance frequency and clips to [0, 1];
                                    the noise stream is seeded from the episode's reset seed, so two
                                    policies evaluated on the same episode meet the same draws
    DelayedResistance(env, quarters) shows the resistance as it stood `quarters` quarter-closes
                                    earlier: surveillance that reports late

The specification string "noise:<sd>" or "delay:<quarters>" names one wrapper (parse_observation).
"""

from collections import deque

import gymnasium as gym
import numpy as np

from ocmdp.envs.wrappers import MechanismObservation

NOISE_SPAWN_KEY = 7  # a spawn key the environment's and the policies' streams (ocmdp.eval.seeds) never use


def _mechanisms(env: gym.Env) -> int:
    if not isinstance(env, MechanismObservation):
        raise ValueError(f"wrap a MechanismObservation over the toy environment, got {type(env).__name__}")
    return env.unwrapped.coupling.n_mechanisms


class NoisyResistance(gym.Wrapper):
    def __init__(self, env: gym.Env, sd: float):
        super().__init__(env)
        if not (np.isfinite(sd) and sd > 0):
            raise ValueError(f"sd must be positive and finite, got {sd}")
        self.sd = sd
        self._m = _mechanisms(env)
        self._rng = np.random.default_rng(np.random.SeedSequence(0, spawn_key=(NOISE_SPAWN_KEY,)))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(NOISE_SPAWN_KEY,)))
        obs, info = self.env.reset(seed=seed, options=options)
        return self._noisy(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs), reward, terminated, truncated, info

    def _noisy(self, obs: np.ndarray) -> np.ndarray:
        out = np.array(obs, dtype=np.float32)
        out[: self._m] = np.clip(out[: self._m] + self.sd * self._rng.standard_normal(self._m), 0.0, 1.0)
        return out


class DelayedResistance(gym.Wrapper):
    def __init__(self, env: gym.Env, quarters: int):
        super().__init__(env)
        if not isinstance(quarters, int) or quarters < 1:
            raise ValueError(f"quarters must be a positive integer, got {quarters!r}")
        self.quarters = quarters
        self._m = _mechanisms(env)
        self._history: deque[np.ndarray] = deque(maxlen=quarters + 1)  # resistance block at the start of each quarter, oldest first
        self._quarter: int | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._history.clear()
        self._history.append(obs[: self._m].copy())
        self._quarter = info["quarter"]
        return self._delayed(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info["quarter"] != self._quarter:
            self._history.append(obs[: self._m].copy())
            self._quarter = info["quarter"]
        return self._delayed(obs), reward, terminated, truncated, info

    def _delayed(self, obs: np.ndarray) -> np.ndarray:
        # the oldest block held is at most `quarters` closes back; before that many closes it is the episode's start
        out = np.array(obs, dtype=np.float32)
        out[: self._m] = self._history[0]
        return out


def parse_observation(spec: str | None):
    """"noise:<sd>" or "delay:<quarters>" -> a function wrapping an environment; None -> the identity."""
    if spec is None:
        return lambda env: env
    kind, _, value = spec.partition(":")
    if kind == "noise":
        sd = float(value)
        return lambda env: NoisyResistance(env, sd)
    if kind == "delay":
        quarters = int(value)
        return lambda env: DelayedResistance(env, quarters)
    raise ValueError(f"observation must be 'noise:<sd>' or 'delay:<quarters>', got {spec!r}")

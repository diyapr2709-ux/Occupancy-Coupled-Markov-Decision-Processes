"""A planner that learns the OC-MDP's resistance model from data instead of being given it: an arm-1 comparator.

    learn(env, episodes, first_episode)   explore the cell's true kernel with plain_mdp.RandomClassPerQuarter, fit the
                                          toy kernel's own model to the trajectories (fit_ocmdp), and refit on the
                                          first n episodes for the identifiability check
    LearnedModelReplanner(env, fit)       the every-quarter replanner planning on the fitted model, from the true
                                          resistance and its own occupancy, rebuilt from its prescribing record

Rules: decisions/2026-12-07-value-of-coupling.md, addendum 5. The model class is the environment's: per-mechanism
kappa and delta, one occupancy memory lam and a discrete delay. C and the failure law are given, as to every planner
here; only the resistance dynamics are learned. The fit reads each quarter's realised shares, resistance at each
quarter's start and the episode's starting occupancy mu0, which reset sets and lam does not touch. It never reads the
environment's running occupancy, which is computed with the true lam and would reveal it. The planner likewise rebuilds
its occupancy and pending quarters from the shares it prescribed, with the fitted lam and delay.
"""

from collections import deque
from dataclasses import replace

import numpy as np
import torch

from plain_mdp import RandomClassPerQuarter, quarterly_shares

from ocmdp.baselines.oracle import FullInformationOracle
from ocmdp.theory.mean_field import MeanFieldModel, MeanFieldState

LEARNER = "model-learning replanner"
DELAYS = (0, 1, 2, 3, 4)  # candidate delays, wider than any cell uses
LAMS = tuple(i / 100 for i in range(100))  # candidate memories, 0.00 to 0.99
SUBSETS = (1, 2, 5, 10, 20)  # exploration episodes the identifiability check refits on
RECOVERY = {"lam": 0.02, "kappa": 0.01, "delta": 0.005}  # E5: what counts as recovering a parameter


def normalised_shares(log, n_drugs: int) -> np.ndarray:
    """(Q, A) shares, normalised a second time as OccupancyMeasure stores them, so the rebuilt recursion is the environment's."""
    shares = quarterly_shares(log, n_drugs)
    return shares / shares.sum(axis=1, keepdims=True)


def occupancy_paths(mu0: np.ndarray, shares: np.ndarray, lams: np.ndarray, delay: int) -> np.ndarray:
    """(L, Q, A) occupancy the kernel sees after each quarter's close, for every lam at once, by OccupancyMeasure's
    recursion: the quarter's share joins the pending queue, and once more than `delay` are pending the oldest enters."""
    lam = np.asarray(lams, dtype=np.float64)[:, None]
    mu = np.tile(np.asarray(mu0, dtype=np.float64), (lam.shape[0], 1))
    pending: deque[np.ndarray] = deque()
    out = np.empty((lam.shape[0], *shares.shape))
    for q, d in enumerate(shares):
        pending.append(d)
        if len(pending) > delay:
            mu = lam * mu + (1.0 - lam) * pending.popleft()
        out[:, q] = mu
    return out


def _rates(pressure: np.ndarray, r0: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares kappa, delta of y = kappa pressure (1 - r0) - delta r0 for one mechanism, kappa held non-negative; and the residual."""
    X = np.stack([pressure * (1.0 - r0), -r0], axis=1)
    kappa, delta = np.linalg.lstsq(X, y, rcond=None)[0]
    if kappa < 0:
        kappa, delta = 0.0, float(np.linalg.lstsq(X[:, 1:], y, rcond=None)[0][0])
    residual = float(np.sum((y - X @ np.array([kappa, delta])) ** 2))
    return float(kappa), float(delta), residual


def fit_ocmdp(logs: list, cross_resistance: np.ndarray, delays=DELAYS, lams=LAMS) -> dict:
    """Profile least squares over (delay, lam): per candidate, kappa and delta per mechanism by least squares; keep the
    candidate with the smallest residual over all mechanisms and transitions, ties to the smaller delay, then lam.

    The fit fails (`failed` names why) where some delta is not positive or kappa + delta exceeds one.
    """
    C = np.asarray(cross_resistance, dtype=np.float64)
    n_drugs, n_mech = C.shape
    episodes = [(np.asarray(log.resistance, dtype=np.float64), normalised_shares(log, n_drugs), np.asarray(log.occupancy[0], dtype=np.float64))
                for log in logs]  # fmt: skip
    r0 = np.concatenate([r[:-1] for r, _, _ in episodes])
    y = np.concatenate([r[1:] - r[:-1] for r, _, _ in episodes])
    best = None
    for delay in delays:
        pressure = np.concatenate([occupancy_paths(mu0, shares, lams, delay) for _, shares, mu0 in episodes], axis=1) @ C  # (L, T, M)
        for i, lam in enumerate(lams):
            fitted = [_rates(pressure[i, :, j], r0[:, j], y[:, j]) for j in range(n_mech)]
            residual = sum(f[2] for f in fitted)
            if best is None or residual < best["residual"]:
                best = {"delay": int(delay), "lam": float(lam), "kappa": [f[0] for f in fitted], "delta": [f[1] for f in fitted], "residual": residual}
    kappa, delta = np.array(best["kappa"]), np.array(best["delta"])
    failed = None
    if np.any(delta <= 0):
        failed = f"delta not positive on mechanisms {np.flatnonzero(delta <= 0).tolist()}"
    elif np.any(kappa + delta > 1):
        failed = f"kappa + delta above one on mechanisms {np.flatnonzero(kappa + delta > 1).tolist()}"
    return {**best, "transitions": int(len(y)), "failed": failed}


def recovered(fit: dict, lam: float, delay: int, kappa, delta) -> bool:
    """E5: the fitted delay is the true one and lam, kappa and delta lie within RECOVERY of the truth."""
    return bool(fit["delay"] == delay and abs(fit["lam"] - lam) <= RECOVERY["lam"]
                and np.all(np.abs(np.asarray(fit["kappa"]) - kappa) <= RECOVERY["kappa"])
                and np.all(np.abs(np.asarray(fit["delta"]) - delta) <= RECOVERY["delta"]))  # fmt: skip


def learn(env, episodes: int, first_episode: int) -> dict:
    """Explore `episodes` episodes of `env`'s true kernel, eval_seed(first_episode + e), and fit; refit on the first n
    of them for each n in SUBSETS up to `episodes`, recording each fit and whether it recovers the truth."""
    from ocmdp.eval.rollout import rollout
    from ocmdp.eval.seeds import eval_seed
    from ocmdp.envs.toy import per_mechanism

    toy = env.unwrapped
    explore = RandomClassPerQuarter(toy.coupling.identical_row_classes(), toy.coupling.n_drugs)
    seeds = [eval_seed(first_episode + e) for e in range(episodes)]
    logs = [rollout(env, explore, seed) for seed in seeds]
    n_mech = toy.coupling.n_mechanisms
    truth = {"lam": toy.config.lam, "delay": toy.config.delay, "kappa": per_mechanism(toy.config.kappa, n_mech).tolist(),
             "delta": per_mechanism(toy.config.delta, n_mech).tolist()}  # fmt: skip
    subsets = {}
    for n in [n for n in SUBSETS if n <= episodes]:
        fit = fit_ocmdp(logs[:n], toy.coupling.matrix)
        subsets[str(n)] = {**fit, "recovered": recovered(fit, truth["lam"], truth["delay"], truth["kappa"], truth["delta"])}
    fit = subsets[str(episodes)] if str(episodes) in subsets else fit_ocmdp(logs, toy.coupling.matrix)
    return {"fit": fit, "truth": truth, "subsets": subsets, "episode_seeds": seeds, "policy": explore.name}


class _TrackedMeanField(MeanFieldModel):
    """MeanFieldModel at the fitted parameters whose state comes from the planner's own record, not the environment's occupancy."""

    def __init__(self, config, planner: "LearnedModelReplanner"):
        super().__init__(config)
        self._planner = planner

    def state_from_env(self, env) -> MeanFieldState:
        return self._planner.tracked_state(env)


class LearnedModelReplanner(FullInformationOracle):
    """FullInformationOracle replanning every quarter on the fitted model; executed on the true environment.

    The plan's starting state is the true resistance with the occupancy and pending quarters rebuilt from mu0 and the
    shares this policy has prescribed in the episode, under the fitted lam and delay.
    """

    def __init__(self, env, fit: dict, name: str = LEARNER, **planner_settings):
        super().__init__(env, replan_every=1, name=name, **planner_settings)
        self.fit = fit
        config = replace(self.env.config, kappa=tuple(fit["kappa"]), delta=tuple(fit["delta"]), lam=fit["lam"], delay=fit["delay"])
        self.model = _TrackedMeanField(config, self)

    def reset(self) -> None:
        super().reset()
        self._mu0, self._quarter, self._counts, self._shares = None, None, None, []

    def act(self, obs: np.ndarray, info: dict, rng: np.random.Generator) -> int:
        if self._mu0 is None:
            self._mu0 = np.asarray(info["occupancy"], dtype=np.float64)  # at reset: the history before the episode, independent of lam
        if info["quarter"] != self._quarter:
            if self._counts is not None:
                self._shares.append(self._counts / self._counts.sum())
            self._quarter, self._counts = info["quarter"], np.zeros(len(info["fail_prob"]))
        action = super().act(obs, info, rng)
        self._counts[action] += 1
        return action

    def tracked_state(self, env) -> MeanFieldState:
        state = env.unwrapped.state()
        if state["decision"] != 0 or len(self._shares) != state["quarter"]:
            raise RuntimeError("the learned planner's record does not match the episode it is planning in")
        mu, pending = self._mu0.copy(), deque()
        for d in self._shares:
            pending.append(d / d.sum())
            if len(pending) > self.fit["delay"]:
                mu = self.fit["lam"] * mu + (1.0 - self.fit["lam"]) * pending.popleft()
        as_t = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float64))  # noqa: E731
        return MeanFieldState(as_t(state["resistance"]), as_t(mu), tuple(as_t(d) for d in pending))

"""The robustness diagnostic (experiments/evaluate_checkpoints.py) and its observation wrappers (experiments/observation_wrappers.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
from ocmdp.envs.wrappers import MechanismObservation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import evaluate_checkpoints
        import observation_wrappers
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return evaluate_checkpoints, observation_wrappers


def paired_env(**kwargs):
    return MechanismObservation(ToyOCMDPEnv(ToyConfig.paired(decisions_per_quarter=3, horizon_quarters=5, markov_observation=True, **kwargs)))


def run_quarters(env, seed, n_quarters):
    """Observations after each quarter close, and the true resistance at those times."""
    obs, info = env.reset(seed=seed)
    seen, truth = [obs.copy()], [info["resistance"].copy()]
    for q in range(n_quarters):
        while info["quarter"] == q:
            obs, _, _, _, info = env.step(q % env.action_space.n)
        seen.append(obs.copy())
        truth.append(info["resistance"].copy())
    return np.stack(seen), np.stack(truth)


def test_delayed_resistance_shows_the_block_one_quarter_stale(modules):
    _, wrappers = modules
    plain, truth = run_quarters(paired_env(), seed=0, n_quarters=4)
    delayed, _ = run_quarters(wrappers.DelayedResistance(paired_env(), 1), seed=0, n_quarters=4)
    m = 2
    assert np.allclose(plain[:, :m], truth)  # the undelayed block is the current resistance
    assert np.allclose(delayed[0, :m], truth[0])  # nothing older than the start exists yet
    assert np.allclose(delayed[1:, :m], truth[:-1])  # afterwards, the previous quarter's resistance
    assert np.array_equal(delayed[:, m:], plain[:, m:])  # every other block untouched


def test_noisy_resistance_perturbs_only_the_resistance_block_and_repeats_per_episode_seed(modules):
    _, wrappers = modules
    plain, _ = run_quarters(paired_env(), seed=3, n_quarters=2)
    noisy_a, _ = run_quarters(wrappers.NoisyResistance(paired_env(), 0.05), seed=3, n_quarters=2)
    noisy_b, _ = run_quarters(wrappers.NoisyResistance(paired_env(), 0.05), seed=3, n_quarters=2)
    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a[:, :2], plain[:, :2])
    assert np.array_equal(noisy_a[:, 2:], plain[:, 2:])
    assert noisy_a.min() >= 0.0 and noisy_a.max() <= 1.0


@pytest.mark.parametrize("spec, kind", [("noise:0.1", "NoisyResistance"), ("delay:2", "DelayedResistance")])
def test_parse_observation_names_the_wrapper(modules, spec, kind):
    _, wrappers = modules
    assert type(wrappers.parse_observation(spec)(paired_env())).__name__ == kind
    assert wrappers.parse_observation(None)(paired_env()).__class__ is MechanismObservation
    with pytest.raises(ValueError):
        wrappers.parse_observation("blur:1")


def test_wrappers_need_a_mechanism_observation(modules):
    _, wrappers = modules
    with pytest.raises(ValueError):
        wrappers.NoisyResistance(ToyOCMDPEnv(ToyConfig.paired(markov_observation=True)), 0.1)


@pytest.mark.parametrize("spec", ["training", "cross:rho=0.3,spread=0.3,seed=1", "rates:factor=1.5", "noise:sigma=0.2", "observe:noise=0.05", "observe:delay=1"])
def test_instance_specifications_parse(modules, spec):
    evaluate, _ = modules
    kind, params = evaluate.parse_instance(spec)
    assert spec.startswith(kind)


@pytest.mark.parametrize("spec", ["cross:rho=0.3", "rates:gain=2", "observe:noise=0.1,delay=1", "warp:x=1", "noise:sigma"])
def test_malformed_instance_specifications_are_refused(modules, spec):
    evaluate, _ = modules
    with pytest.raises(ValueError):
        evaluate.parse_instance(spec)


def test_perturbed_cross_resistance_keeps_the_mechanism_structure_and_stays_valid(modules):
    evaluate, _ = modules
    c = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = evaluate.perturbed_cross_resistance(c, rho=0.3, spread=0.2, seed=0)
    assert p.shape == c.shape and (p >= 0).all() and (p <= 1).all()
    assert (p[c > 0] >= 0.8).all() and (p[c == 0] <= 0.3).all()
    assert not np.array_equal(p[0], p[1])  # tied drugs come apart
    assert np.array_equal(p, evaluate.perturbed_cross_resistance(c, rho=0.3, spread=0.2, seed=0))
    assert np.array_equal(evaluate.perturbed_cross_resistance(c, rho=0.0, spread=0.0, seed=0), c)


def _report(sigma_noise=0.0):
    toy = ToyOCMDPEnv(ToyConfig.paired(markov_observation=True, expected_reward=True))
    from dataclasses import asdict

    instance = {k: v for k, v in asdict(toy.config).items() if k != "resistance_noise"}
    return {"instance": instance, "condition": "c-given"}


def test_build_env_perturbs_the_dynamics_but_not_what_the_agent_sees(modules):
    evaluate, wrappers = modules
    report = _report()
    plain = evaluate.build_env(report, 0.0, "training")
    cross = evaluate.build_env(report, 0.0, "cross:rho=0.3,spread=0.3,seed=0")
    rates = evaluate.build_env(report, 0.0, "rates:factor=1.5")
    noise = evaluate.build_env(report, 0.0, "noise:sigma=0.4")
    assert np.array_equal(plain.unwrapped.coupling.matrix, np.array(report["instance"]["cross_resistance"]))
    assert not np.array_equal(cross.unwrapped.coupling.matrix, plain.unwrapped.coupling.matrix)
    assert np.array_equal(cross.mechanism_map, plain.unwrapped.coupling.matrix)  # the observation keeps the training C
    assert cross.observation_space == plain.observation_space
    assert np.allclose(rates.unwrapped.kappa, 1.5 * plain.unwrapped.kappa) and np.allclose(rates.unwrapped.delta, 1.5 * plain.unwrapped.delta)
    assert noise.unwrapped.config.resistance_noise == 0.4 and plain.unwrapped.config.resistance_noise == 0.0
    assert isinstance(evaluate.build_env(report, 0.0, "observe:delay=1"), wrappers.DelayedResistance)
    assert isinstance(evaluate.build_env(report, 0.0, "observe:noise=0.1"), wrappers.NoisyResistance)


def test_mechanism_shock_family_changes_one_kappa_entry_and_nothing_else(modules):
    evaluate, _ = modules
    from dataclasses import asdict

    sizes = (8, 5, 4, 2, 1)
    toy = ToyOCMDPEnv(ToyConfig(cross_resistance=tuple(tuple(float(j == m) for j in range(5)) for m, n in enumerate(sizes) for _ in range(n)),
                                markov_observation=True, expected_reward=True))  # fmt: skip
    report = {"instance": {k: v for k, v in asdict(toy.config).items() if k != "resistance_noise"}, "condition": "c-given"}
    family = evaluate.FAMILIES["mechanism_shock"]
    assert len(family) == 5 and all(evaluate.parse_instance(spec)[0] == "shock" for spec in family)
    training = asdict(evaluate.build_env(report, 0.0, "training").unwrapped.config)
    for j, spec in enumerate(family):
        env = evaluate.build_env(report, 0.0, spec)
        shocked = asdict(env.unwrapped.config)
        assert shocked["kappa"] == tuple(0.2 if i == j else 0.1 for i in range(5))
        assert {k: v for k, v in shocked.items() if k != "kappa"} == {k: v for k, v in training.items() if k != "kappa"}
        assert np.array_equal(env.mechanism_map, toy.coupling.matrix)
    with pytest.raises(ValueError):
        evaluate.build_env(report, 0.0, "shock:mechanism=5,factor=2")

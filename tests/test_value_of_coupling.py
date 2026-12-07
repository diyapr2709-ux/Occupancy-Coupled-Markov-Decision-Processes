"""experiments/plain_mdp.py, experiments/sweep_value_of_coupling.py and experiments/train_mdp_ablation.py: the memoryless
planner coincides with the aware one exactly where the coupling vanishes and plans on this quarter's share elsewhere; the
plain-MDP view keeps resistance and time, zeroes the rest, starts from the method's weights and never moves the weights
that read a zeroed input; the readings and growth verdicts follow their written rules; both drivers run end to end."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
TINY = ["learning_starts=48", "batch_size=32", "hidden_dim=16", "dual_update_every=40"]


def _module(name: str):
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(scope="module")
def plain():
    return _module("plain_mdp")


@pytest.fixture(scope="module")
def sweep():
    return _module("sweep_value_of_coupling")


@pytest.fixture(scope="module")
def ablation():
    return _module("train_mdp_ablation")


@pytest.fixture(scope="module")
def train_agent():
    return _module("train_agent")


def short_env(lam: float, delay: int, sigma: float = 0.0):
    """Two classes of two drugs over six quarters of five decisions: short enough to replan every quarter in a test."""
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv

    config = ToyConfig.paired(lam=lam, delay=delay, horizon_quarters=6, decisions_per_quarter=5, expected_reward=True,
                              markov_observation=True, r0_spread=0.04, mu0_spread=0.5, resistance_noise=sigma)  # fmt: skip
    return ToyOCMDPEnv(config)


FAST = dict(steps=20, refine_steps=5, n_random=2)


def test_memoryless_model_sets_pressure_from_this_quarters_share(plain):
    from ocmdp.core.selection import resistance_step

    env = short_env(lam=0.8, delay=1)
    model = plain.MemorylessMeanField(env.config)
    assert model.lam == 0.0 and model.config.delay == 0 and env.config.lam == 0.8 and env.config.delay == 1
    schedule = torch.tensor([[[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)  # one drug of class 1, then of class 0
    _, rs, final = model.simulate(schedule)
    C = np.asarray(env.config.cross_resistance)
    r1 = resistance_step(model.r0.numpy(), schedule[0, 0].numpy() @ C, model.kappa.numpy(), model.delta.numpy())
    r2 = resistance_step(r1, schedule[0, 1].numpy() @ C, model.kappa.numpy(), model.delta.numpy())
    np.testing.assert_allclose(rs[0, 1].numpy(), r1, rtol=0, atol=1e-15)
    np.testing.assert_allclose(rs[0, 2].numpy(), r2, rtol=0, atol=1e-15)
    assert final.pending == ()


def test_memoryless_state_drops_the_pending_quarters_and_keeps_the_true_resistance(plain):
    from ocmdp.theory.mean_field import MeanFieldModel

    env = short_env(lam=0.8, delay=3)
    obs, info = env.reset(seed=0)
    for drug in (0, 2):  # two quarters of prescribing, both still pending under delay 3
        while info["quarter"] == (0 if drug == 0 else 1):
            obs, _, _, _, info = env.step(drug)
    true, memoryless = MeanFieldModel.state_from_env(env), plain.MemorylessMeanField.state_from_env(env)
    assert len(true.pending) == 2 and memoryless.pending == ()
    assert torch.equal(true.resistance, memoryless.resistance) and torch.equal(true.occupancy, memoryless.occupancy)


def test_memoryless_replanner_equals_the_aware_replanner_at_the_control(plain):
    from ocmdp.baselines.oracle import FullInformationOracle
    from ocmdp.eval.rollout import rollout

    for sigma in (0.0, 0.2):
        env = short_env(lam=0.0, delay=0, sigma=sigma)
        aware = rollout(env, FullInformationOracle(env, replan_every=1, **FAST), 10_000)
        memoryless = rollout(env, plain.MemorylessReplanner(env, **FAST), 10_000)
        assert np.array_equal(aware.actions, memoryless.actions)
        assert np.array_equal(aware.fail_prob, memoryless.fail_prob)


def test_memoryless_replanner_keeps_every_setting_but_its_model(plain):
    from ocmdp.baselines.oracle import FullInformationOracle

    env = short_env(lam=0.9, delay=3)
    aware, memoryless = FullInformationOracle(env, replan_every=1), plain.MemorylessReplanner(env)
    for field in ("replan_every", "steps", "refine_steps", "n_random", "seed"):
        assert getattr(aware, field) == getattr(memoryless, field)
    assert aware.model.lam == 0.9 and aware.model.config.delay == 3
    assert memoryless.model.lam == 0.0 and memoryless.model.config.delay == 0 and memoryless.name == plain.MEMORYLESS_REPLANNER


def test_calibration_recovers_the_true_law_where_the_memoryless_law_is_exact(plain, train_agent):
    env = train_agent.make_env(0.0, (8, 5, 4, 2, 1), delay=0, lam=0.0)
    fit = plain.calibrate(env, 3, 50)
    assert fit["failed"] is None and fit["transitions"] == 3 * 40 and fit["episode_seeds"] == [10_050, 10_051, 10_052]
    np.testing.assert_allclose(fit["background"], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["response"], 0.10, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["reversion"], 0.05, rtol=0, atol=1e-9)


def test_affine_law_at_the_instances_rates_is_the_memoryless_model(plain):
    env = short_env(lam=0.8, delay=1)
    plainly = plain.MemorylessMeanField(env.config)
    affine = plain.AffineMemorylessMeanField(env.config, [0.0, 0.0], [0.10, 0.10], [0.05, 0.05])
    schedule = torch.softmax(torch.randn(3, 6, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64), -1)
    for a, b in zip(plainly.simulate(schedule)[:2], affine.simulate(schedule)[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-15)


def test_calibration_under_memory_moves_the_pressure_into_the_background(plain, train_agent):
    env = train_agent.make_env(0.0, (2, 2), delay=3, lam=0.9)
    fit = plain.calibrate(env, 3, 50)
    assert fit["failed"] is None
    assert min(fit["background"]) > 0 and min(fit["response"]) >= 0  # this quarter's share has no immediate effect under delay 3
    replanner = plain.MemorylessReplanner(env, name=plain.CALIBRATED_REPLANNER, law=fit)
    assert isinstance(replanner.model, plain.AffineMemorylessMeanField) and replanner.model.config.delay == 0
    np.testing.assert_array_equal(replanner.model.background.numpy(), fit["background"])
    assert plain.MemorylessReplanner(env).model.__class__ is plain.MemorylessMeanField


def test_delayed_affine_law_at_the_instances_rates_is_the_mean_field_at_lam_zero(plain):
    from ocmdp.theory.mean_field import MeanFieldModel, MeanFieldState

    env = short_env(lam=0.8, delay=3)
    true_lam0 = MeanFieldModel(env.config, lam=0.0)
    affine = plain.AffineDelayedMeanField(env.config, [0.0, 0.0], [0.10, 0.10], [0.05, 0.05])
    assert affine.lam == 0.0 and affine.config.delay == 3
    state = MeanFieldState(torch.tensor([0.1, 0.3], dtype=torch.float64), torch.tensor([0.4, 0.1, 0.3, 0.2], dtype=torch.float64),
                           (torch.tensor([1.0, 0, 0, 0], dtype=torch.float64), torch.tensor([0, 0, 0.5, 0.5], dtype=torch.float64)))  # fmt: skip
    schedule = torch.softmax(torch.randn(3, 6, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64), -1)
    for a, b in zip(true_lam0.simulate(schedule, state)[:2], affine.simulate(schedule, state)[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-15)


def test_lagged_shares_and_the_lagged_fit_where_it_is_exact(plain, train_agent):
    env = train_agent.make_env(0.0, (8, 5, 4, 2, 1), delay=3, lam=0.0)
    fit = plain.calibrate(env, 3, 50, lag=3)
    assert fit["failed"] is None and fit["lag"] == 3
    np.testing.assert_allclose(fit["background"], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["response"], 0.10, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit["reversion"], 0.05, rtol=0, atol=1e-9)
    from ocmdp.eval.rollout import rollout

    log = rollout(env, plain.RandomClassPerQuarter(env.unwrapped.coupling.identical_row_classes(), 20), 10_050)
    shares, lagged = plain.quarterly_shares(log, 20), plain.driving_shares(log, 20, 3)
    np.testing.assert_array_equal(lagged[3:], shares[:-3])
    np.testing.assert_array_equal(lagged[:3], np.tile(log.occupancy[0], (3, 1)))
    np.testing.assert_array_equal(plain.driving_shares(log, 20, 0), shares)


def test_delay_aware_replanner_keeps_the_delay_and_the_pending_quarters(plain, train_agent):
    env = train_agent.make_env(0.0, (2, 2), delay=3, lam=0.9)
    fit = plain.calibrate(env, 3, 50, lag=3)
    planner = plain.DelayAwareReplanner(env, law=fit)
    assert planner.name == plain.CALIBRATED_DELAY_AWARE_REPLANNER and planner.replan_every == 1
    assert isinstance(planner.model, plain.AffineDelayedMeanField) and planner.model.config.delay == 3 and planner.model.lam == 0.0
    from ocmdp.theory.mean_field import MeanFieldModel

    assert planner.model.state_from_env == MeanFieldModel.state_from_env  # the true state, pending quarters included


def test_exploration_gives_one_class_a_quarter_in_equal_expected_shares(plain, train_agent):
    from ocmdp.eval.rollout import rollout

    env = train_agent.make_env(0.0, (3, 1), delay=1, lam=0.8)
    log = rollout(env, plain.RandomClassPerQuarter(env.unwrapped.coupling.identical_row_classes(), 4), 10_050)
    shares = plain.quarterly_shares(log, 4)
    pressure = shares @ env.unwrapped.coupling.matrix
    assert np.all(np.isclose(pressure, 0.0) | np.isclose(pressure, 1.0)) and np.allclose(pressure.sum(axis=1), 1.0)
    assert 0 < pressure[:, 0].sum() < len(pressure)  # both classes are drawn over 40 quarters


def test_a_fit_outside_the_accepted_law_fails_by_name(plain):
    from ocmdp.eval.rollout import EpisodeLog

    quarters = 4
    r = np.array([[0.5], [0.6], [0.7], [0.8], [0.9]])  # rising under no pressure: delta_hat would be negative
    log = EpisodeLog(actions=np.zeros(quarters, dtype=int), decision_quarter=np.arange(quarters), failures=np.zeros(quarters, bool),
                     violations=np.zeros(quarters, bool), resistance=r, occupancy=np.ones((quarters + 1, 1)), fail_prob=r)  # fmt: skip
    fit = plain.fit_law([log], np.zeros((1, 1)))
    assert fit["failed"] is not None and "reversion not positive" in fit["failed"]


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_plain_view_keeps_resistance_and_time_and_zeroes_the_rest(plain, train_agent, delay):
    full = train_agent.make_env(0.2, (3, 2, 1), delay=delay, lam=0.8)
    view = plain.PlainMDPView(train_agent.make_env(0.2, (3, 2, 1), delay=delay, lam=0.8))
    assert view.observation_space == full.observation_space
    m, k = 3, 3
    (a, info), (b, _) = full.reset(seed=4), view.reset(seed=4)
    seen_nonzero_dropped = False
    for step in range(5 * 25):  # five quarters, a different drug each quarter
        drug = (step // 25) % 6
        assert b.shape == a.shape and b.dtype == np.float32
        np.testing.assert_array_equal(b[:m], a[:m])
        assert b[m + k] == a[m + k]
        dropped = np.ones(a.shape[0], dtype=bool)
        dropped[:m], dropped[m + k] = False, False
        assert not b[dropped].any()
        seen_nonzero_dropped |= bool(a[dropped].any())
        (a, *_), (b, *_) = full.step(drug), view.step(drug)
    assert seen_nonzero_dropped  # the full observation did carry what the view removes


def test_native_view_holds_exactly_the_kept_entries(plain, train_agent):
    full = train_agent.make_env(0.0, (8, 5, 4, 2, 1), delay=3, lam=0.9)
    zeroed = plain.PlainMDPView(train_agent.make_env(0.0, (8, 5, 4, 2, 1), delay=3, lam=0.9))
    native = plain.PlainMDPView(train_agent.make_env(0.0, (8, 5, 4, 2, 1), delay=3, lam=0.9), native=True)
    assert native.observation_space.shape == (6,) and zeroed.observation_space == full.observation_space
    (a, _), (b, _), (c, _) = full.reset(seed=3), zeroed.reset(seed=3), native.reset(seed=3)
    for step in range(3 * 25):
        assert c.dtype == np.float32
        np.testing.assert_array_equal(c, a[zeroed.kept])
        np.testing.assert_array_equal(c, b[zeroed.kept])
        drug = (step // 25) % 20
        (a, *_), (b, *_), (c, *_) = full.step(drug), zeroed.step(drug), native.step(drug)


def test_plain_view_refuses_anything_but_the_methods_observation(plain):
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv
    from ocmdp.envs.wrappers import MechanismObservation

    with pytest.raises(ValueError, match="MechanismObservation"):
        plain.PlainMDPView(ToyOCMDPEnv(ToyConfig(markov_observation=True)))
    with pytest.raises(ValueError, match="markov_observation"):
        plain.PlainMDPView(MechanismObservation(ToyOCMDPEnv(ToyConfig())))


def test_plain_view_starts_from_the_methods_weights_and_never_moves_the_weights_of_zeroed_inputs(plain, train_agent):
    from ocmdp.agents.oc_sac import Agent, SACConfig, parameter_sha256, train

    cfg = SACConfig(total_quarters=240, learning_starts=48, batch_size=32, hidden_dim=16, dual_update_every=40, temperature="fixed", alpha=0.1)
    full = train(train_agent.make_env(0.0, (2, 1), delay=3, lam=0.9), cfg, 0)
    env = plain.PlainMDPView(train_agent.make_env(0.0, (2, 1), delay=3, lam=0.9))
    result = train(env, cfg, 0)
    assert result.parameter_sha256["initial"] == full.parameter_sha256["initial"]
    toy = env.unwrapped
    torch.manual_seed(0)  # as train() builds its agent, so the initial weights can be compared column by column
    initial = Agent(env.observation_space.shape[0], torch.tensor(toy.coupling.matrix, dtype=torch.float32),
                    torch.tensor(toy.coupling.mechanism_assignment(), dtype=torch.float32), toy.coupling.n_mechanisms, cfg, toy.config.lam)  # fmt: skip
    assert parameter_sha256(initial) == result.parameter_sha256["initial"]
    trained, start = dict(result.agent.named_parameters()), dict(initial.named_parameters())
    first_layers = [name for name in trained if name.endswith("state_encoder.0.weight")]  # every network's first layer, targets included
    assert {"actor.scorer.state_encoder.0.weight", "q1.state_encoder.0.weight", "q2.state_encoder.0.weight"} <= set(first_layers)
    for name in first_layers:
        assert torch.equal(trained[name][:, ~torch.from_numpy(env.kept)], start[name][:, ~torch.from_numpy(env.kept)]), name
        assert not torch.equal(trained[name][:, torch.from_numpy(env.kept)], start[name][:, torch.from_numpy(env.kept)]), name


def test_reading_and_growth_verdicts_follow_the_written_rules(sweep):
    assert sweep.reading([0.001, 0.002]) == "larger" and sweep.reading([-0.002, -0.001]) == "smaller"
    assert sweep.reading([-0.001, 0.001]) == "no evidence" and sweep.reading([0.0, 0.0]) == "no evidence"
    rng = np.random.default_rng(0)
    noise = lambda: 1e-4 * rng.standard_normal(20)  # noqa: E731
    up = [(f"x{i}", 0.01 * i + noise()) for i in range(4)]
    down = [(label, -d) for label, d in up]
    flat = [(f"x{i}", noise()) for i in range(4)]
    zigzag = [(f"x{i}", 0.01 * (i % 2) + noise()) for i in range(4)]
    assert sweep.trend(up)["verdict"] == "grows"
    assert sweep.trend(down)["verdict"] == "shrinks"
    assert sweep.trend(flat)["verdict"] == "no evidence"
    assert sweep.trend(zigzag)["verdict"] == "non-monotone"
    assert len(sweep.trend(up)["adjacent"]) == 3 and sweep.trend(up)["end_to_end"]["from"] == "x0"


def test_cell_summary_pairs_by_episode(sweep):
    aware = np.array([0.20, 0.21, 0.22, 0.23])
    rates = {sweep.AWARE: aware, sweep.MEMORYLESS_REPLANNER: aware + np.array([0.01, 0.02, 0.0, 0.03]),
             "greedy": aware + 0.05, "tuned rotation": aware + 0.01, "uniform": aware + 0.1}  # fmt: skip
    gap = sweep.summarise_cell(rates)["memoryless minus aware"]
    assert gap["mean"] == pytest.approx(0.015) and gap["n"] == 4
    assert gap["episodes_where_aware_fails_less"] == 3 and gap["episodes_tied"] == 1


def test_welch_interval_matches_its_formula(ablation):
    a, b = np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 5.0, 7.0])
    lo, hi = ablation.welch_ci95(a, b)
    va, vb = a.var(ddof=1) / 3, b.var(ddof=1) / 4
    df = (va + vb) ** 2 / (va**2 / 2 + vb**2 / 3)
    half = _module("stats").t_quantile(0.975, df) * np.sqrt(va + vb)
    assert (lo + hi) / 2 == pytest.approx(3.0) and (hi - lo) / 2 == pytest.approx(half)
    assert ablation.welch_ci95([1.0], b) is None


def test_planner_sweep_runs_the_control_and_finds_no_difference_and_a_rerun_reproduces(tmp_path):
    cmd = [sys.executable, "experiments/sweep_value_of_coupling.py", "--tier", "dev", "--instances", "2,1", "--lams", "0.0",
           "--delays", "0", "--sigmas", "0.0", "--episodes", "2", "--workers", "2", "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    (path,) = tmp_path.glob("planner_*.json")
    report = json.loads(path.read_text())
    assert report["control_check"] == {"passed": True, "max_abs_d": 0.0, "cells": 1}
    cell = report["summary"]["class sizes [2, 1], noise 0.0"]["cells"]["0.0|0"]
    assert cell["memoryless minus aware"]["reading"] == "no evidence" and cell["memoryless minus aware"]["episodes_tied"] == 2
    assert set(cell["policies"]) == {"aware replanner", "memoryless replanner", "calibrated memoryless replanner", "delay-aware replanner",
                                     "calibrated delay-aware replanner", "model-learning replanner", "greedy", "tuned rotation", "uniform"}  # fmt: skip
    (learner,) = [r for r in report["results"] if r["group"] == "model-learning replanner"]
    assert learner["learned"]["fit"]["delay"] == 0 and learner["learned"]["fit"]["lam"] == 0.0
    assert report["evaluation_episode_seeds"] == [10_000, 10_001]
    assert (tmp_path / f"{path.stem}.txt").read_text().count("passed") == 1
    (calibrated,) = [r for r in report["results"] if r["group"] == "calibrated memoryless replanner"]
    assert calibrated["calibration"]["episode_seeds"] == list(range(10_050, 10_070)) and calibrated["calibration"]["failed"] is None
    np.testing.assert_allclose(calibrated["calibration"]["response"], 0.10, rtol=0, atol=1e-9)

    # a launch of one group is not summarised here; read beside the first, its aware replanner must reproduce bit for bit
    again = tmp_path / "again"
    result = subprocess.run([*cmd[:-1], str(again), "--groups", "aware replanner"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    (second,) = again.glob("planner_*.json")
    assert "not_summarised" in json.loads(second.read_text()) and not list(again.glob("planner_*.txt"))
    read = subprocess.run([sys.executable, "experiments/read_value_of_coupling.py", "--planner", str(path), str(second), "--out", str(again)],
                          cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert read.returncode == 0, read.stderr
    (addendum,) = again.glob("addendum_*.json")
    record = json.loads(addendum.read_text())
    assert record["merge_problems"] == [] and record["calibration_check"]["passed"] is True

    # the delay-aware replanners at lam 0, delay 1: the uncalibrated one is the true model, the calibrated one is exact
    delayed = tmp_path / "delayed"
    args = ["--tier", "dev", "--instances", "2,1", "--lams", "0.0", "--delays", "1", "--sigmas", "0.0", "--episodes", "2", "--workers", "2",
            "--out", str(delayed), "--groups", "aware replanner", "delay-aware replanner", "calibrated delay-aware replanner", "references"]  # fmt: skip
    result = subprocess.run([sys.executable, "experiments/sweep_value_of_coupling.py", *args], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    (third,) = delayed.glob("planner_*.json")
    read = subprocess.run([sys.executable, "experiments/read_value_of_coupling.py", "--planner", str(third), "--out", str(delayed)],
                          cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert read.returncode == 0, read.stderr
    record = json.loads(next(delayed.glob("addendum_*.json")).read_text())
    assert record["delay_aware_check"] == {"cells": 1, "passed": True} and record["calibration_check"]["passed"] is True
    cell = record["planner"]["class sizes [2, 1], noise 0.0"]["cells"]["0.0|1"]
    assert cell["delay-aware replanner"]["episodes_tied"] == 2 and cell["calibrated delay-aware replanner"]["n"] == 2


def test_ablation_driver_pairs_the_views(tmp_path):
    cmd = [sys.executable, "experiments/train_mdp_ablation.py", "--tier", "dev", "--condition", "c-given", "--class-sizes", "2", "1",
           "--cells", "0.8:1", "0:0", "--seeds", "0", "1", "--sigmas", "0.0", "--quarters", "240", "--episodes", "2", "--workers", "2",
           "--set", "temperature=fixed", *TINY, "--set-oc-sac", "alpha=0.03", "--set-sac", "alpha=0.1", "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OCMDP_CANARY": "tiny"})
    assert result.returncode == 0, result.stderr
    (path,) = [p for p in tmp_path.glob("ablation_*.json") if not p.name.endswith(".raw.json")]
    report = json.loads(path.read_text())
    raw = json.loads((tmp_path / f"{path.stem}.raw.json").read_text())
    assert "summary" not in raw and raw["runs"] == report["runs"] and raw["baselines"] == report["baselines"]
    assert report["pairing_defects"] == [] and report["errors"] == []
    assert len(report["runs"]) == 2 * 2 * 2 * 2  # cells x agents x seeds x views
    runs = {(r["variant"], r["view"], r["lam"], r["seed"]): r for r in report["runs"]}
    for variant in ("oc-sac", "sac"):
        for seed in (0, 1):
            full, plain_run = runs[(variant, "full", 0.8, seed)], runs[(variant, "plain-mdp", 0.8, seed)]
            assert full["parameter_sha256"]["initial"] == plain_run["parameter_sha256"]["initial"]
            assert full["parameter_sha256"]["final"] != plain_run["parameter_sha256"]["final"]
            assert plain_run["checkpoints"][0]["path"].endswith(f"{variant}_plain-mdp_lam0.8_delay1_sigma0.0_seed{seed}_q240.pt")
    assert report["sac_config"]["oc-sac"]["alpha"] == 0.03 and report["sac_config"]["sac"]["alpha"] == 0.1
    summary = report["summary"]["0.0"]["oc-sac"]
    assert set(summary["cells"]) == {"0.8:1", "0.0:0"}
    assert summary["cells"]["0.8:1"]["plain minus full (paired by seed)"]["n"] == 2
    assert set(summary["cells"]["0.8:1"]["references"]) == {"uniform", "greedy", "oracle[replans every quarter]", "memoryless replanner"}
    assert list(summary["change of the gap between cells (Welch)"]) == ["0.8:1 minus 0.0:0"]


@pytest.mark.parametrize("setting", ["entropy_of=occupancy", "state_entropy=0.1"])
def test_ablation_driver_refuses_settings_that_read_past_the_view(tmp_path, setting):
    cmd = [sys.executable, "experiments/train_mdp_ablation.py", "--tier", "dev", "--condition", "c-given", "--seeds", "0",
           "--quarters", "240", "--set", "temperature=fixed", "alpha=0.1", *TINY, setting, "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2 and "refuses" in result.stderr
    assert not list(tmp_path.iterdir())


def test_ablation_summary_failure_is_recorded_per_noise_level(ablation, monkeypatch):
    def summarise(runs, baselines, cells, sigma, views):
        if sigma == 0.2:
            raise ValueError("metric values contain NaN")
        return {"oc-sac": {}}

    monkeypatch.setattr(ablation, "summarise", summarise)
    out = ablation.summaries([], {"0.0": {}, "0.2": {}}, [(0.8, 1)], [0.0, 0.2], [])
    assert out == {"0.0": {"oc-sac": {}}, "0.2": {"not_summarised": "ValueError('metric values contain NaN')"}}
    failed = [{"job": ["references", [0.8, 1], 0.0], "error": "RuntimeError()"}]
    assert "not_summarised" in ablation.summaries([], {"0.0": {}, "0.2": {}}, [(0.8, 1)], [0.0, 0.2], failed)["0.0"]
    report = {"launch_id": "x", "class_structure": {"class_sizes": [2, 1]}, "condition": "c-given",
              "args": {"quarters": 240, "seeds": [0], "episodes": 2}, "pairing_defects": [], "sac_config": {}, "summary": {"0.2": out["0.2"]}}  # fmt: skip
    assert "noise 0.2: not summarised (ValueError('metric values contain NaN'))" in ablation.text_reading(report, "0.0:0")


def test_ablation_pairing_exempts_only_the_native_view_from_equal_initial_weights(ablation):
    host = {"pid": 7, "machine": "m"}
    def run(view, job, initial):
        return {"lam": 0.8, "delay": 1, "sigma": 0.0, "variant": "sac", "seed": 0, "view": view,
                "host": {**host, "job_in_process": job}, "parameter_sha256": {"initial": initial}}  # fmt: skip

    views = ("full", "plain-mdp", "plain-mdp-native")
    assert ablation.pairing_defects([run("full", 1, "a"), run("plain-mdp", 2, "a"), run("plain-mdp-native", 3, "b")], views) == []
    assert "different weights" in ablation.pairing_defects([run("full", 1, "a"), run("plain-mdp", 2, "c"), run("plain-mdp-native", 3, "b")], views)[0]
    assert "one view after the other" in ablation.pairing_defects([run("full", 1, "a"), run("plain-mdp", 3, "a"), run("plain-mdp-native", 4, "b")], views)[0]
    assert "only" in ablation.pairing_defects([run("full", 1, "a"), run("plain-mdp", 2, "a")], views)[0]


def test_ablation_driver_runs_the_native_view_and_refuses_views_without_full(tmp_path):
    base = [sys.executable, "experiments/train_mdp_ablation.py", "--tier", "dev", "--condition", "c-given", "--class-sizes", "2", "1",
            "--cells", "0.8:1", "--seeds", "0", "1", "--sigmas", "0.0", "--quarters", "240", "--episodes", "2", "--workers", "2",
            "--set", "temperature=fixed", "alpha=0.1", *TINY, "--out", str(tmp_path)]  # fmt: skip
    refused = subprocess.run([*base, "--views", "plain-mdp", "full"], cwd=ROOT, capture_output=True, text=True)
    assert refused.returncode == 2 and "--views must start with full" in refused.stderr
    result = subprocess.run([*base, "--views", "full", "plain-mdp", "plain-mdp-native"], cwd=ROOT, capture_output=True, text=True,
                            env={**os.environ, "OCMDP_CANARY": "tiny"})  # fmt: skip
    assert result.returncode == 0, result.stderr
    (path,) = [p for p in tmp_path.glob("ablation_*.json") if not p.name.endswith(".raw.json")]
    report = json.loads(path.read_text())
    assert report["pairing_defects"] == [] and set(report["views"]) == {"full", "plain-mdp", "plain-mdp-native"}
    runs = {(r["variant"], r["view"], r["seed"]): r for r in report["runs"]}
    assert len(runs) == 2 * 3 * 2
    for seed in (0, 1):
        assert runs[("sac", "full", seed)]["parameter_sha256"]["initial"] == runs[("sac", "plain-mdp", seed)]["parameter_sha256"]["initial"]
        assert runs[("sac", "full", seed)]["parameter_sha256"]["initial"] != runs[("sac", "plain-mdp-native", seed)]["parameter_sha256"]["initial"]
    cell = report["summary"]["0.0"]["sac"]["cells"]["0.8:1"]
    for key in ("plain minus full (paired by seed)", "plain-mdp-native minus full (paired by seed)", "plain-mdp-native minus plain-mdp (paired by seed)"):
        assert cell[key]["n"] == 2
    assert set(report["summary"]["0.0"]["sac"]) == {"cells", "change of the gap between cells (Welch)", "change of the native gap between cells (Welch)"}
    assert "plain-mdp-native minus plain-mdp" in (tmp_path / f"{path.stem}.txt").read_text()

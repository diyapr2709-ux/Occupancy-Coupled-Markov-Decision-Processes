"""Per-agent overrides of experiments/train_agent.py (--set-oc-sac, --set-sac): parsing, refusals, the report's per-agent
configurations, pairing at different temperatures, and bit-identity with commit c6cd08c when no per-agent override is given."""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ocmdp.agents import oc_sac
from ocmdp.agents.oc_sac import SACConfig, load_checkpoint
from ocmdp.envs.toy import ToyOCMDPEnv

ROOT = Path(__file__).resolve().parents[1]
BEFORE = ROOT.parent / f"{ROOT.name}-c6cd08c"  # a git worktree of the commit before per-agent overrides
BEFORE_COMMIT = "c6cd08c759470cf08805bfe85e2b84aa5c294e43"
TINY = ["learning_starts=64", "batch_size=32", "hidden_dim=16", "dual_update_every=40"]


@pytest.fixture
def script():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        import train_agent
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return train_agent


def _refusal(capsys, function, *args) -> str:
    with pytest.raises(SystemExit):
        function(argparse.ArgumentParser(), *args)
    return capsys.readouterr().err


# --- parsing and refusals ------------------------------------------------------------------------------------------------------


def test_per_agent_pairs_apply_after_the_shared_ones_and_to_their_own_agent_only(script):
    parser = argparse.ArgumentParser()
    shared = script._parse_overrides(parser, ["temperature=fixed", "alpha=0.1", "learning_starts=2000"], 12_000)
    own = {"oc-sac": ["alpha=0.3", "critic_entropy=0"], "sac": ["temperature=auto", "target_fraction=0.77"]}
    merged = script.variant_overrides(parser, shared, own, 12_000)
    assert merged == {
        "oc-sac": {"temperature": "fixed", "alpha": 0.3, "learning_starts": 2000, "critic_entropy": 0.0},
        "sac": {"temperature": "auto", "alpha": 0.1, "learning_starts": 2000, "target_fraction": 0.77},
    }
    assert shared == {"temperature": "fixed", "alpha": 0.1, "learning_starts": 2000}  # the shared overrides are left as given
    assert type(merged["oc-sac"]["critic_entropy"]) is float and type(merged["oc-sac"]["alpha"]) is float


def test_without_a_per_agent_pair_both_agents_take_the_shared_overrides(script):
    parser = argparse.ArgumentParser()
    shared = script._parse_overrides(parser, ["temperature=fixed", "alpha=0.1"], 12_000)
    for own in ({}, {"oc-sac": [], "sac": []}):
        assert script.variant_overrides(parser, shared, own, 12_000) == {"oc-sac": shared, "sac": shared}


@pytest.mark.parametrize("pair", ["learning_starts=500", "actor_lr=1e-3", "critic_lr=1e-3", "alpha_lr=1e-3", "alpha_init=0.1", "buffer_size=1000",
                                  "batch_size=64", "hidden_dim=64", "gamma=0.9", "tau=0.02", "reward_scale=1", "dual_lr=0.1",
                                  "total_quarters=500", "entropy=action", "drug_embedding=one_hot"])  # fmt: skip
def test_a_shared_setting_is_refused_per_agent(script, capsys, pair):
    for variant in ("oc-sac", "sac"):
        message = _refusal(capsys, script.variant_overrides, {}, {variant: [pair]}, 12_000)
        assert f"--set-{variant} takes only temperature, alpha, target_fraction, critic_entropy" in message
        assert f"{pair.partition('=')[0]} must be equal for both agents" in message


@pytest.mark.parametrize("pair", ["temprature=fixed", "seed=3", "=0.1"])
def test_an_unknown_key_is_refused_per_agent(script, capsys, pair):
    assert f"--set-sac: {pair.partition('=')[0]!r} is not a SACConfig field" in _refusal(capsys, script.variant_overrides, {}, {"sac": [pair]}, 12_000)


def test_a_per_agent_key_without_a_value_is_refused(script, capsys):
    assert "--set-oc-sac takes KEY=VALUE" in _refusal(capsys, script.variant_overrides, {}, {"oc-sac": ["alpha"]}, 12_000)


@pytest.mark.parametrize("pair, reason", [("target_fraction=1.0", "target_fraction strictly between 0 and 1"),
                                          ("target_fraction=0", "target_fraction strictly between 0 and 1"),
                                          ("alpha=-0.1", "finite alpha >= 0"), ("alpha=nan", "finite alpha >= 0"),
                                          ("critic_entropy=2", "critic_entropy must lie in [0, 1]"),
                                          ("temperature=sometimes", "temperature must be 'auto' or 'fixed'"),
                                          ("alpha=high", "--set-oc-sac alpha needs a float")])  # fmt: skip
def test_a_merged_configuration_is_checked_as_the_shared_one_is(script, capsys, pair, reason):
    assert reason in _refusal(capsys, script.variant_overrides, {}, {"oc-sac": [pair]}, 12_000)
    assert reason.replace("--set-oc-sac", "--set") in _refusal(capsys, script._parse_overrides, [pair], 12_000)


def test_a_merged_configuration_is_checked_at_the_run_length_with_the_shared_overrides(script, capsys):
    # the shared learning_starts admits a 200-decision run; checked without it, the per-agent pair would be refused
    shared = script._parse_overrides(argparse.ArgumentParser(), TINY, 200)
    assert script.variant_overrides(argparse.ArgumentParser(), shared, {"sac": ["temperature=auto"]}, 200)["sac"]["learning_starts"] == 64
    assert "learning_starts < total_quarters" in _refusal(capsys, script.variant_overrides, {}, {"sac": ["temperature=auto"]}, 200)
    # the learned temperature's rate follows the run length for each merged configuration
    merged = script.variant_overrides(argparse.ArgumentParser(), {}, {"oc-sac": ["temperature=auto"], "sac": ["temperature=fixed"]}, 48_000)
    assert SACConfig(total_quarters=48_000, **merged["oc-sac"]).alpha_lr == SACConfig(total_quarters=48_000).alpha_lr == 1e-3


def test_a_pair_job_needs_overrides_for_both_agents(script):
    job = (0.0, 0, 200, 1, {"alpha": 0.1}, 0, ((2, 2), None, None), False, None, "c-given", "launch", False)
    with pytest.raises(ValueError, match="overrides for exactly"):
        script.train_and_evaluate_pair(job)


# --- the report and pairing at different temperatures -------------------------------------------------------------------------


PER_AGENT = ["--set-oc-sac", "temperature=fixed", "alpha=0.3", "--set-sac", "target_fraction=0.77", "critic_entropy=0"]


def test_the_report_records_each_agents_merged_configuration(tmp_path):
    command = [sys.executable, "experiments/train_agent.py", "--tier", "dev", "--condition", "c-given", "--seeds", "0", "--sigmas", "0.2",
               "--quarters", "200", "--episodes", "2", "--workers", "2", "--set", *TINY, *PER_AGENT, "--out", str(tmp_path)]  # fmt: skip
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600, env={**os.environ, "OCMDP_CANARY": "tiny"})
    assert result.returncode == 0, result.stdout + result.stderr
    (path,) = tmp_path.glob("train_*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    config = report["sac_config"]
    assert (config["oc-sac"]["temperature"], config["oc-sac"]["alpha"], config["oc-sac"]["critic_entropy"]) == ("fixed", 0.3, 1.0)
    assert (config["sac"]["temperature"], config["sac"]["target_fraction"], config["sac"]["critic_entropy"]) == ("auto", 0.77, 0.0)
    own = {"entropy", *("temperature", "alpha", "target_fraction", "critic_entropy")}
    assert {k: v for k, v in config["oc-sac"].items() if k not in own} == {k: v for k, v in config["sac"].items() if k not in own}
    assert config["sac"]["learning_starts"] == 64 and config["sac"]["total_quarters"] == 200
    assert report["args"]["set_oc_sac"] == ["temperature=fixed", "alpha=0.3"] and report["args"]["set_sac"] == ["target_fraction=0.77", "critic_entropy=0"]
    for run in report["runs"]:  # each agent trained with the configuration its report records
        (checkpoint,) = run["checkpoints"]
        agent, _ = load_checkpoint((tmp_path / checkpoint["path"]).read_bytes())
        assert agent.cfg == SACConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config[run["variant"]].items()})
    oc, sac = (next(r for r in report["runs"] if r["variant"] == v) for v in ("oc-sac", "sac"))
    assert oc["alpha_at_evaluation"] == pytest.approx(0.3) and oc["entropy_range"]["target"] is None and sac["entropy_range"]["target"] is not None
    assert report["pairing_defects"] == []


def test_agents_at_different_temperatures_share_seed_initial_weights_resets_replay_order_and_evaluation(script, monkeypatch):
    monkeypatch.setenv(script.CANARY_ENV, "tiny")
    monkeypatch.setattr(script, "_per_process", {})
    script.platform_fields()  # the canary trains agents of its own; computed once per process, before anything is recorded
    parser = argparse.ArgumentParser()
    shared = script._parse_overrides(parser, TINY, 200)
    overrides = script.variant_overrides(parser, shared, {"oc-sac": PER_AGENT[1:3], "sac": PER_AGENT[4:6]}, 200)
    current, initial, resets, draws = [None], {}, {}, {}
    original_train, original_init = script.train_and_evaluate, oc_sac.Agent.__init__
    original_sample, original_reset = oc_sac._Replay.sample, ToyOCMDPEnv.reset

    def train_and_evaluate(job):
        current[0] = job[0]
        return original_train(job)

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        initial.setdefault(current[0], {k: v.clone() for k, v in self.state_dict().items() if k != "log_alpha"})

    def sample(self, n, rng):
        draws.setdefault(current[0], []).append(copy.deepcopy(rng).integers(self.size, size=n).tolist())
        return original_sample(self, n, rng)

    def reset(self, *, seed=None, options=None):
        resets.setdefault(current[0], []).append(seed)
        return original_reset(self, seed=seed, options=options)

    monkeypatch.setattr(script, "train_and_evaluate", train_and_evaluate)
    monkeypatch.setattr(oc_sac.Agent, "__init__", init)
    monkeypatch.setattr(oc_sac._Replay, "sample", sample)
    monkeypatch.setattr(ToyOCMDPEnv, "reset", reset)
    args = SimpleNamespace(sigmas=[0.2], seeds=[5], quarters=200, episodes=2, diagnose_gap=False, checkpoint_every=None, condition="c-given", tier="dev")
    (job,) = script.training_jobs(args, overrides, 0, ((2, 2), None, None), "launch")
    oc, sac = script.train_and_evaluate_pair(job)
    assert (oc["variant"], oc["seed"], sac["variant"], sac["seed"]) == ("oc-sac", 5, "sac", 5)
    assert initial["oc-sac"].keys() == initial["sac"].keys()
    assert all(torch.equal(initial["oc-sac"][k], initial["sac"][k]) for k in initial["oc-sac"])  # log alpha aside, which only a learned temperature has
    assert len(draws["oc-sac"]) == 200 - 64 + 1 and draws["oc-sac"] == draws["sac"]
    assert resets["oc-sac"] == resets["sac"] and {10_000, 10_001} <= set(resets["oc-sac"])  # training resets, then the evaluation episodes
    assert oc["alpha_at_evaluation"] == pytest.approx(0.3) and sac["entropy_range"]["target"] is not None  # each trained at its own setting


# --- bit-identity with the commit before per-agent overrides ----------------------------------------------------------------------


DRIVER = r"""
import argparse, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace

tree, quarters, pairs = Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, str(tree / "experiments"))
import ocmdp
import train_agent

for module in (ocmdp, train_agent):
    assert Path(module.__file__).resolve().is_relative_to(tree), f"{module.__name__} imported from {module.__file__}, not {tree}"
parser = argparse.ArgumentParser()
overrides = train_agent._parse_overrides(parser, pairs, quarters)
if hasattr(train_agent, "variant_overrides"):  # the code with per-agent overrides, given none, as main() passes them
    overrides = train_agent.variant_overrides(parser, overrides, {"oc-sac": [], "sac": []}, quarters)
args = SimpleNamespace(sigmas=[0.0], seeds=[0], quarters=quarters, episodes=1, diagnose_gap=False, checkpoint_every=None,
                       condition="c-given", tier="dev")
(job,) = train_agent.training_jobs(args, overrides, 0, ((8, 5, 4, 2, 1), None, None), "launch")
runs = []
for run in train_agent.train_and_evaluate_pair(job):
    checkpoints = [hashlib.sha256(blob).hexdigest() for _, blob in run.pop("checkpoints", [])]
    run.pop("host"), run.pop("seconds", None)  # the process and the wall time, which differ between any two processes
    runs.append({"variant": run["variant"], "parameter_sha256": run.get("parameter_sha256"), "checkpoint_sha256": checkpoints,
                 "record_sha256": hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()})
print(json.dumps({"ocmdp": ocmdp.__file__, "train_agent": train_agent.__file__, "runs": runs}))
"""

IDENTITY_QUARTERS = 3_000  # one update window of 400 completes after 1 399 decisions at the default learning_starts
IDENTITY_SETTINGS = {"fixed": ["temperature=fixed", "alpha=0.1"], "learned": ["temperature=auto", "target_fraction=0.89"]}


def _is_worktree_of_the_commit(path: Path) -> bool:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return head.returncode == 0 and head.stdout.strip() == BEFORE_COMMIT and (path / "experiments" / "train_agent.py").is_file()


@pytest.mark.skipif(not (BEFORE.is_dir() and _is_worktree_of_the_commit(BEFORE)), reason=f"no worktree of {BEFORE_COMMIT[:7]} at {BEFORE}")
def test_without_a_per_agent_override_training_is_bit_identical_to_the_commit_before():
    """One paired training per temperature setting on (8, 5, 4, 2, 1), seed 0, noise 0, each tree importing its own code."""
    processes = {}
    for tree in (BEFORE, ROOT):
        for setting, pairs in IDENTITY_SETTINGS.items():
            env = {**os.environ, "PYTHONPATH": str(tree), "OCMDP_CANARY": "tiny", "PYTHONDONTWRITEBYTECODE": "1"}
            processes[tree, setting] = subprocess.Popen([sys.executable, "-c", DRIVER, str(tree), str(IDENTITY_QUARTERS), *pairs], cwd=tree,
                                                        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip
    results = {}
    for key, process in processes.items():
        out, err = process.communicate(timeout=3_000)
        assert process.returncode == 0, err
        results[key] = json.loads(out.strip().splitlines()[-1])
        assert Path(results[key]["ocmdp"]).resolve().is_relative_to(key[0].resolve())
    for setting in IDENTITY_SETTINGS:
        before, after = results[BEFORE, setting]["runs"], results[ROOT, setting]["runs"]
        assert [r["variant"] for r in before] == [r["variant"] for r in after] == ["oc-sac", "sac"]
        for old, new in zip(before, after):
            assert set(old["parameter_sha256"]) == {"initial", "after_first_window", "final"}
            assert new == old, f"{setting} {old['variant']}: {old} != {new}"
            print(f"{setting} {old['variant']}: {json.dumps(old)}")  # the compared hashes, for a log of the check
